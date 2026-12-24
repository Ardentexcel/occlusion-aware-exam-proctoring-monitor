"""Rolling-window detector for attention anomalies and repeated nodding."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Tuple

from src.config import MonitorConfig
from src.occlusion_handler import TrackingStatus


@dataclass
class AlertEvent:
    """Structured event logged for human proctor review and LLM summarization."""

    event_type: str  # LOOKING_LEFT, LOOKING_RIGHT, LOOKING_DOWN, LOOKING_UP, REPEATED_NODDING, FACE_OCCLUDED
    timestamp_sec: float
    duration_sec: float
    severity: str  # "LOW", "MEDIUM", "HIGH"
    details: str

    def to_dict(self) -> Dict[str, object]:
        return {
            "event_type": self.event_type,
            "timestamp_sec": round(self.timestamp_sec, 2),
            "duration_sec": round(self.duration_sec, 2),
            "severity": self.severity,
            "details": self.details,
        }


class BehaviorDetector:
    """Converts smoothed head pose and occlusion status into debounced review flags.

    Uses rolling windows and hold durations instead of single-frame thresholds to
    minimize false positives (blinking, coughing, camera jitter, brief glances).
    """

    def __init__(self, config: MonitorConfig) -> None:
        self.config = config
        self._pitch_history: Deque[Tuple[float, float]] = deque()
        self._gaze_candidate: Optional[str] = None
        self._gaze_started_at: Optional[float] = None
        self._active_gaze_emitted: bool = False
        self._active_gaze_event: Optional[AlertEvent] = None

        self._active_occlusion_event: Optional[AlertEvent] = None
        self._last_occlusion_alert_at: float = -1e9
        self._last_nod_alert_at: float = -1e9

        self.active_flags: List[str] = []

    def _reset_gaze_state(self) -> None:
        self._gaze_candidate = None
        self._gaze_started_at = None
        self._active_gaze_emitted = False
        self._active_gaze_event = None

    def _classify_gaze_direction(self, yaw: float, pitch: float) -> Optional[str]:
        if yaw <= -self.config.yaw_threshold_deg:
            return "LOOKING_LEFT"
        if yaw >= self.config.yaw_threshold_deg:
            return "LOOKING_RIGHT"
        if pitch >= self.config.pitch_down_threshold_deg:
            return "LOOKING_DOWN"
        if pitch <= -self.config.pitch_up_threshold_deg:
            return "LOOKING_UP"
        return None

    def _required_hold(self, event_type: str) -> float:
        if event_type in ("LOOKING_DOWN", "LOOKING_UP"):
            return self.config.pitch_hold_seconds
        return self.config.gaze_hold_seconds

    def _detect_repeated_nodding(self, timestamp: float, pitch: float) -> Optional[AlertEvent]:
        self._pitch_history.append((timestamp, pitch))
        cutoff = timestamp - self.config.nod_window_seconds
        while self._pitch_history and self._pitch_history[0][0] < cutoff:
            self._pitch_history.popleft()

        if timestamp - self._last_nod_alert_at < self.config.nod_cooldown_seconds:
            return None

        if len(self._pitch_history) < 6:
            return None

        # Count alternating direction reversals with amplitude >= nod_min_amplitude_deg
        min_amp = self.config.nod_min_amplitude_deg
        direction = 0  # +1 moving up in pitch, -1 moving down in pitch
        anchor = self._pitch_history[0][1]
        extreme = anchor
        reversals = 0

        for _, val in self._pitch_history:
            if direction == 0:
                if abs(val - anchor) >= min_amp:
                    direction = 1 if val > anchor else -1
                    extreme = val
            elif direction == 1:
                if val > extreme:
                    extreme = val
                elif extreme - val >= min_amp:
                    reversals += 1
                    direction = -1
                    extreme = val
            else:  # direction == -1
                if val < extreme:
                    extreme = val
                elif val - extreme >= min_amp:
                    reversals += 1
                    direction = 1
                    extreme = val

        if reversals >= self.config.nod_min_reversals:
            self._last_nod_alert_at = timestamp
            window_span = self._pitch_history[-1][0] - self._pitch_history[0][0]
            self._pitch_history.clear()
            return AlertEvent(
                event_type="REPEATED_NODDING",
                timestamp_sec=timestamp,
                duration_sec=max(1.0, window_span),
                severity="MEDIUM",
                details=f"Detected {reversals} pitch reversals (>= {min_amp:.0f} deg) within {self.config.nod_window_seconds:.1f}s window",
            )
        return None

    def update(self, timestamp: float, tracking: TrackingStatus) -> List[AlertEvent]:
        """Process one frame's TrackingStatus and return newly triggered AlertEvents."""
        new_events: List[AlertEvent] = []
        flags: List[str] = []

        if tracking.state == "FACE_OCCLUDED":
            flags.append("FACE_OCCLUDED")
            # Do not attribute occlusion to gaze deviation.
            self._reset_gaze_state()
            self._pitch_history.clear()

            if self._active_occlusion_event is not None:
                self._active_occlusion_event.duration_sec = tracking.dropout_duration_sec
            elif timestamp - self._last_occlusion_alert_at >= self.config.occlusion_alert_cooldown_seconds:
                event = AlertEvent(
                    event_type="FACE_OCCLUDED",
                    timestamp_sec=timestamp - tracking.dropout_duration_sec,
                    duration_sec=tracking.dropout_duration_sec,
                    severity="HIGH",
                    details=f"Sustained face occlusion / visibility loss ({tracking.reason})",
                )
                self._active_occlusion_event = event
                self._last_occlusion_alert_at = timestamp
                new_events.append(event)

            self.active_flags = flags
            return new_events

        # Face returned from sustained occlusion
        if self._active_occlusion_event is not None:
            self._active_occlusion_event = None

        if tracking.state == "OCCLUDED_BRIEF":
            flags.append("OCCLUDED_BRIEF")
            # Hold gaze state cleanly without advancing or firing false positives.
            self.active_flags = flags
            return new_events

        if tracking.pose is None:
            self.active_flags = flags
            return new_events

        yaw, pitch, _roll = tracking.pose
        direction = self._classify_gaze_direction(yaw, pitch)

        if direction is None:
            self._reset_gaze_state()
        else:
            if direction != self._gaze_candidate:
                self._gaze_candidate = direction
                self._gaze_started_at = timestamp
                self._active_gaze_emitted = False
                self._active_gaze_event = None

            hold_sec = timestamp - (self._gaze_started_at if self._gaze_started_at is not None else timestamp)
            if hold_sec >= self._required_hold(direction):
                flags.append(direction)
                if not self._active_gaze_emitted:
                    event = AlertEvent(
                        event_type=direction,
                        timestamp_sec=self._gaze_started_at if self._gaze_started_at is not None else timestamp,
                        duration_sec=hold_sec,
                        severity="MEDIUM" if direction in ("LOOKING_LEFT", "LOOKING_RIGHT", "LOOKING_DOWN") else "LOW",
                        details=f"Sustained {direction.replace('_', ' ').lower()} (yaw={yaw:+.1f} deg, pitch={pitch:+.1f} deg)",
                    )
                    self._active_gaze_emitted = True
                    self._active_gaze_event = event
                    new_events.append(event)
                elif self._active_gaze_event is not None:
                    self._active_gaze_event.duration_sec = hold_sec

        nod_event = self._detect_repeated_nodding(timestamp, pitch)
        if nod_event is not None:
            flags.append("REPEATED_NODDING")
            new_events.append(nod_event)

        self.active_flags = flags
        return new_events
