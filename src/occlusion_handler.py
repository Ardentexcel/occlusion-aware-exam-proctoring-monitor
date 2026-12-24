"""Occlusion state machine: separates brief tracking loss from sustained occlusion."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

from src.config import MonitorConfig
from src.smoothing import PoseSmoother


@dataclass
class TrackingStatus:
    """Output of the occlusion handler for a single frame."""

    state: str  # "TRACKING", "OCCLUDED_BRIEF", or "FACE_OCCLUDED"
    pose: Optional[Tuple[float, float, float]]
    dropout_duration_sec: float
    is_occluded: bool
    occlusion_alert_active: bool
    reason: str = ""


class OcclusionHandler:
    """Tracks landmark visibility and bridges brief face dropouts smoothly.

    Design rationale:
    - Brief occlusion (e.g., hand passing across face for < 1.5s) uses damped Kalman
      prediction and reports OCCLUDED_BRIEF so downstream gaze detectors do not emit
      false positives.
    - Sustained occlusion (>= 1.5s) escalates to FACE_OCCLUDED so the proctor sees
      a dedicated visibility alert rather than a misleading "looking away" flag.
    """

    def __init__(self, config: MonitorConfig) -> None:
        self.config = config
        self.smoother = PoseSmoother(
            ema_alpha=config.ema_alpha,
            process_var=config.kalman_process_var,
            measurement_var=config.kalman_measurement_var,
            velocity_damping=config.kalman_velocity_damping,
        )
        self._last_timestamp: Optional[float] = None
        self._dropout_started_at: Optional[float] = None
        self.total_dropout_frames: int = 0
        self.total_frames: int = 0
        self.total_brief_occlusions: int = 0
        self.total_sustained_occlusions: int = 0
        self._counted_current_brief: bool = False
        self._counted_current_sustained: bool = False

    def reset_smoother(self) -> None:
        self.smoother.reset()

    def process(
        self,
        timestamp: float,
        raw_pose: Optional[Tuple[float, float, float]],
        reason_if_missing: str = "",
    ) -> TrackingStatus:
        self.total_frames += 1
        dt = 0.033 if self._last_timestamp is None else max(0.001, timestamp - self._last_timestamp)
        self._last_timestamp = timestamp

        if raw_pose is not None:
            self._dropout_started_at = None
            self._counted_current_brief = False
            self._counted_current_sustained = False
            smoothed_pose = self.smoother.update(raw_pose, dt)
            return TrackingStatus(
                state="TRACKING",
                pose=smoothed_pose,
                dropout_duration_sec=0.0,
                is_occluded=False,
                occlusion_alert_active=False,
                reason="",
            )

        # Face / pose missing or heavily occluded
        self.total_dropout_frames += 1
        if self._dropout_started_at is None:
            self._dropout_started_at = timestamp
        dropout_sec = max(0.0, timestamp - self._dropout_started_at)

        if dropout_sec < self.config.max_occlusion_bridge_seconds:
            if not self._counted_current_brief:
                self.total_brief_occlusions += 1
                self._counted_current_brief = True
            predicted = self.smoother.predict_only(dt)
            return TrackingStatus(
                state="OCCLUDED_BRIEF",
                pose=predicted,
                dropout_duration_sec=dropout_sec,
                is_occluded=True,
                occlusion_alert_active=False,
                reason=reason_if_missing or "brief_tracking_dropout",
            )

        if not self._counted_current_sustained:
            # Reclassify this episode from brief to sustained so counts stay mutually exclusive.
            if self._counted_current_brief and self.total_brief_occlusions > 0:
                self.total_brief_occlusions -= 1
                self._counted_current_brief = False
            self.total_sustained_occlusions += 1
            self._counted_current_sustained = True
        return TrackingStatus(
            state="FACE_OCCLUDED",
            pose=None,
            dropout_duration_sec=dropout_sec,
            is_occluded=True,
            occlusion_alert_active=True,
            reason=reason_if_missing or "sustained_face_occlusion",
        )
