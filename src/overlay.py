"""OpenCV HUD overlay for live monitoring and demo recordings."""

from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np

from src.occlusion_handler import TrackingStatus


def draw_hud(
    frame: np.ndarray,
    tracking: TrackingStatus,
    active_flags: List[str],
    fps: float,
    calibrated: bool,
    nose_pt: Optional[Tuple[int, int]] = None,
    nose_end_pt: Optional[Tuple[int, int]] = None,
    simulated_occlusion: bool = False,
) -> np.ndarray:
    """Render clean status panel, head-direction arrow, and active alert banners."""
    out = frame.copy()
    h, w = out.shape[:2]

    # Semi-transparent top status panel
    overlay = out.copy()
    cv2.rectangle(overlay, (10, 10), (min(w - 10, 420), 140), (20, 20, 28), -1)
    cv2.addWeighted(overlay, 0.72, out, 0.28, 0, out)

    state_color = {
        "TRACKING": (80, 220, 120),
        "OCCLUDED_BRIEF": (0, 200, 255),
        "FACE_OCCLUDED": (60, 70, 255),
    }.get(tracking.state, (200, 200, 200))

    cv2.putText(out, f"State: {tracking.state}", (22, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.68, state_color, 2)

    if tracking.pose is not None:
        yaw, pitch, roll = tracking.pose
        cv2.putText(
            out,
            f"Yaw: {yaw:+5.1f}  Pitch: {pitch:+5.1f}  Roll: {roll:+5.1f}",
            (22, 68),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (235, 235, 240),
            1,
        )
    else:
        cv2.putText(
            out,
            f"Pose unavailable ({tracking.dropout_duration_sec:.1f}s)",
            (22, 68),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (120, 140, 255),
            1,
        )

    cal_label = "Calibrated" if calibrated else "Calibrating... look straight"
    cv2.putText(
        out,
        f"FPS: {fps:4.1f}  |  {cal_label}",
        (22, 96),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (190, 195, 205),
        1,
    )

    hint = "Keys: [q] quit  [c] recalibrate  [o] toggle occlusion test"
    if simulated_occlusion:
        hint = "SIMULATED OCCLUSION ON  |  press [o] to release"
    cv2.putText(out, hint, (22, 124), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (170, 200, 255), 1)

    if nose_pt is not None and nose_end_pt is not None and tracking.state == "TRACKING":
        cv2.arrowedLine(out, nose_pt, nose_end_pt, (0, 215, 255), 3, tipLength=0.25)

    if active_flags:
        banner_text = "REVIEW FLAG: " + " | ".join(active_flags)
        cv2.rectangle(out, (10, h - 54), (w - 10, h - 12), (35, 35, 200), -1)
        cv2.putText(out, banner_text, (22, h - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    return out
