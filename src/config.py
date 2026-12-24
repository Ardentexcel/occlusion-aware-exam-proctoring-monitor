"""Central configuration for thresholds, smoothing, and occlusion handling."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class MonitorConfig:
    # Head-pose thresholds (degrees relative to neutral baseline)
    yaw_threshold_deg: float = 22.0
    pitch_down_threshold_deg: float = 18.0
    pitch_up_threshold_deg: float = 20.0

    # Sustained duration required before raising an alert (reduces single-frame false positives)
    gaze_hold_seconds: float = 2.0
    pitch_hold_seconds: float = 2.5

    # Repeated nodding detection (rolling window peak-reversal heuristic)
    nod_window_seconds: float = 5.0
    nod_min_amplitude_deg: float = 8.0
    nod_min_reversals: int = 4  # ~2 full up-down nod cycles
    nod_cooldown_seconds: float = 4.0

    # Occlusion handling
    # Brief tracking loss (< max_occlusion_bridge_seconds) uses damped prediction without false flags.
    max_occlusion_bridge_seconds: float = 1.5
    occlusion_alert_cooldown_seconds: float = 3.0

    # Smoothing parameters (tuned for responsive head turns while damping 1-2 deg landmark jitter)
    ema_alpha: float = 0.65
    kalman_process_var: float = 25.0
    kalman_measurement_var: float = 2.0
    kalman_velocity_damping: float = 0.85

    # Auto-calibration of neutral pose on startup (number of initial valid frames)
    calibration_frames: int = 15

    # Minimum share of key facial landmarks that must stay inside the image bounds
    min_inframe_landmark_ratio: float = 0.85
