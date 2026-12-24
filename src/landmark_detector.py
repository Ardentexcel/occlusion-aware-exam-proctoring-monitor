"""MediaPipe facial landmark detector supporting both legacy and Tasks APIs.

- MediaPipe <= 0.10.21 exposes `mp.solutions.face_mesh` (zero manual model download).
- MediaPipe >= 0.10.31 removed `mp.solutions` and uses `mediapipe.tasks.python.vision.FaceLandmarker`.
"""

from __future__ import annotations

import os
import urllib.request
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "face_landmarker.task"


class FaceLandmarkDetector:
    """Unified wrapper returning 2D pixel landmarks for the primary face in a BGR frame."""

    def __init__(
        self,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        model_path: Optional[Path] = None,
    ) -> None:
        import mediapipe as mp

        self._mp = mp
        self._backend: str
        self._detector = None

        if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
            self._backend = "solutions"
            self._detector = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
        else:
            self._backend = "tasks"
            target_model = Path(model_path) if model_path else DEFAULT_MODEL_PATH
            if not target_model.exists():
                target_model.parent.mkdir(parents=True, exist_ok=True)
                print(f"Downloading MediaPipe FaceLandmarker model to {target_model} ...")
                urllib.request.urlretrieve(FACE_LANDMARKER_URL, str(target_model))

            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            base_options = mp_python.BaseOptions(model_asset_path=str(target_model))
            options = vision.FaceLandmarkerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.IMAGE,
                num_faces=1,
                min_face_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            self._detector = vision.FaceLandmarker.create_from_options(options)

    @property
    def backend_name(self) -> str:
        return self._backend

    def detect(self, frame_bgr: np.ndarray) -> Tuple[Optional[List[Tuple[float, float]]], str]:
        """Return (landmarks_2d_px, missing_reason)."""
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        if self._backend == "solutions":
            results = self._detector.process(rgb)
            if not results.multi_face_landmarks:
                return None, "face_not_detected"
            raw_lms = results.multi_face_landmarks[0].landmark
        else:
            mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
            results = self._detector.detect(mp_image)
            if not results.face_landmarks:
                return None, "face_not_detected"
            raw_lms = results.face_landmarks[0]

        landmarks_2d = [(lm.x * w, lm.y * h) for lm in raw_lms]
        return landmarks_2d, ""

    def close(self) -> None:
        if self._detector is not None and hasattr(self._detector, "close"):
            self._detector.close()
