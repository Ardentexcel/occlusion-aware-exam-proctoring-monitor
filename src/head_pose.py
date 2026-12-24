"""3D head-pose estimation (yaw, pitch, roll) using OpenCV solvePnP."""

from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np

# MediaPipe Face Mesh indices for 6 stable anchor points:
# Nose tip (1), Chin (152), Viewer-left eye corner (33), Viewer-right eye corner (263),
# Viewer-left mouth corner (61), Viewer-right mouth corner (291).
LANDMARK_INDICES = (1, 152, 33, 263, 61, 291)

# Canonical 3D face model (arbitrary consistent units, right-handed head coordinates)
MODEL_POINTS_3D = np.array(
    [
        (0.0, 0.0, 0.0),        # Nose tip
        (0.0, -330.0, -65.0),   # Chin
        (-225.0, 170.0, -135.0),  # Left eye outer corner
        (225.0, 170.0, -135.0),   # Right eye outer corner
        (-150.0, -150.0, -125.0), # Left mouth corner
        (150.0, -150.0, -125.0),  # Right mouth corner
    ],
    dtype=np.float64,
)


class HeadPoseEstimator:
    """Estimates 3D head orientation from MediaPipe 2D landmarks via solvePnP."""

    def __init__(self, calibration_frames: int = 15, min_inframe_ratio: float = 0.85) -> None:
        self.calibration_frames = calibration_frames
        self.min_inframe_ratio = min_inframe_ratio
        self._calibration_samples: List[Tuple[float, float, float]] = []
        self.baseline: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.is_calibrated: bool = calibration_frames <= 0

    def reset_calibration(self) -> None:
        self._calibration_samples.clear()
        self.baseline = (0.0, 0.0, 0.0)
        self.is_calibrated = self.calibration_frames <= 0

    def estimate(
        self,
        landmarks_2d: List[Tuple[float, float]],
        frame_shape: Tuple[int, int],
    ) -> Tuple[Optional[Tuple[float, float, float]], Optional[Tuple[int, int]], Optional[Tuple[int, int]], str]:
        """Return (relative_pose, nose_pt, nose_end_pt, missing_reason).

        relative_pose is (yaw_deg, pitch_deg, roll_deg) relative to the calibrated neutral pose.
        Positive yaw = looking right; positive pitch = looking down (nodding downward).
        """
        h, w = frame_shape
        in_bounds = 0
        image_points: List[Tuple[float, float]] = []

        for idx in LANDMARK_INDICES:
            if idx >= len(landmarks_2d):
                return None, None, None, "incomplete_landmarks"
            x, y = landmarks_2d[idx]
            if 0.0 <= x < w and 0.0 <= y < h:
                in_bounds += 1
            image_points.append((x, y))

        if in_bounds / len(LANDMARK_INDICES) < self.min_inframe_ratio:
            return None, None, None, "landmarks_out_of_frame"

        img_pts = np.array(image_points, dtype=np.float64)
        focal_length = float(w)
        camera_matrix = np.array(
            [
                [focal_length, 0.0, w / 2.0],
                [0.0, focal_length, h / 2.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        dist_coeffs = np.zeros((4, 1), dtype=np.float64)

        success, rvec, tvec = cv2.solvePnP(
            MODEL_POINTS_3D,
            img_pts,
            camera_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not success:
            return None, None, None, "solvepnp_failed"

        rmat, _ = cv2.Rodrigues(rvec)
        angles, *_ = cv2.RQDecomp3x3(rmat)

        # RQDecomp3x3 returns degrees around (X, Y, Z) -> map to (yaw, pitch, roll).
        raw_pitch = float(angles[0])
        raw_yaw = float(angles[1])
        raw_roll = float(angles[2])

        # Wrap angles into [-90, 90] range to avoid 180-degree flips from canonical model orientation.
        def _normalize_angle(angle: float) -> float:
            while angle > 90.0:
                angle -= 180.0
            while angle < -90.0:
                angle += 180.0
            return angle

        raw_pose = (
            _normalize_angle(raw_yaw),
            _normalize_angle(raw_pitch),
            _normalize_angle(raw_roll),
        )

        # Collect neutral baseline frames so tilted laptop webcams still read near (0, 0, 0).
        if not self.is_calibrated:
            self._calibration_samples.append(raw_pose)
            if len(self._calibration_samples) >= self.calibration_frames:
                arr = np.array(self._calibration_samples, dtype=np.float64)
                med = np.median(arr, axis=0)
                self.baseline = (float(med[0]), float(med[1]), float(med[2]))
                self.is_calibrated = True

        rel_pose = (
            raw_pose[0] - self.baseline[0],
            raw_pose[1] - self.baseline[1],
            raw_pose[2] - self.baseline[2],
        )

        nose_end_3d = np.array([(0.0, 0.0, 320.0)], dtype=np.float64)
        nose_end_2d, _ = cv2.projectPoints(nose_end_3d, rvec, tvec, camera_matrix, dist_coeffs)
        nose_pt = (int(img_pts[0][0]), int(img_pts[0][1]))
        nose_end_pt = (int(nose_end_2d[0][0][0]), int(nose_end_2d[0][0][1]))

        return rel_pose, nose_pt, nose_end_pt, ""
