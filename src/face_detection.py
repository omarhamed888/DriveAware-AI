"""Face and facial landmark detection using MediaPipe (with OpenCV fallback).

Supports both:
  1. MediaPipe Tasks API (`mediapipe.tasks.python.vision.FaceLandmarker`) — modern API.
  2. Legacy MediaPipe `mp.solutions.face_mesh` — if installed on older environments.
  3. OpenCV Haar Cascade fallback — guarantees graceful operation if MediaPipe model
     files are unavailable offline.
"""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .config import FACE_LANDMARKER_MODEL_PATH

FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)


@dataclass
class FaceResult:
    """Detected face bounding box and normalized/pixel 2D facial landmarks."""

    bbox: Tuple[int, int, int, int]               # (x1, y1, x2, y2) in pixels
    landmarks: Optional[np.ndarray]               # Shape (N, 2) float32 in pixels, or None (Haar)
    backend: str                                  # "mediapipe_tasks" | "mediapipe_solutions" | "opencv_haar"
    confidence: float = 1.0


def ensure_face_landmarker_model(model_path: Path = FACE_LANDMARKER_MODEL_PATH) -> Optional[Path]:
    """Download the official MediaPipe FaceLandmarker task bundle if missing."""
    if model_path.exists() and model_path.stat().st_size > 100_000:
        return model_path
    try:
        model_path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(FACE_LANDMARKER_URL, str(model_path))
        if model_path.exists() and model_path.stat().st_size > 100_000:
            return model_path
    except Exception:
        pass
    return None


class FaceDetector:
    """Unified face & landmark detector for real-time webcam and video analysis."""

    def __init__(self, prefer_mediapipe: bool = True, auto_download: bool = True) -> None:
        self.backend = "opencv_haar"
        self._tasks_landmarker = None
        self._solutions_mesh = None
        self._haar_cascade = None
        self._haar_eye_cascade = None

        if prefer_mediapipe:
            if self._init_mediapipe_tasks(auto_download=auto_download):
                return
            if self._init_mediapipe_solutions():
                return

        self._init_haar()

    def _init_mediapipe_tasks(self, auto_download: bool = True) -> bool:
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            model_path = FACE_LANDMARKER_MODEL_PATH
            if not model_path.exists() and auto_download:
                ensure_face_landmarker_model(model_path)
            if not model_path.exists():
                return False

            base_options = mp_python.BaseOptions(model_asset_path=str(model_path))
            options = vision.FaceLandmarkerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.IMAGE,
                num_faces=1,
                min_face_detection_confidence=0.45,
                min_face_presence_confidence=0.45,
                min_tracking_confidence=0.45,
            )
            self._tasks_landmarker = vision.FaceLandmarker.create_from_options(options)
            self._mp = mp
            self.backend = "mediapipe_tasks"
            return True
        except Exception:
            self._tasks_landmarker = None
            return False

    def _init_mediapipe_solutions(self) -> bool:
        try:
            import mediapipe as mp

            if not hasattr(mp, "solutions") or not hasattr(mp.solutions, "face_mesh"):
                return False
            self._solutions_mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.45,
                min_tracking_confidence=0.45,
            )
            self.backend = "mediapipe_solutions"
            return True
        except Exception:
            self._solutions_mesh = None
            return False

    def _init_haar(self) -> None:
        face_xml = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        eye_xml = cv2.data.haarcascades + "haarcascade_eye.xml"
        self._haar_cascade = cv2.CascadeClassifier(face_xml)
        self._haar_eye_cascade = cv2.CascadeClassifier(eye_xml)
        self.backend = "opencv_haar"

    def detect(self, frame_bgr: np.ndarray) -> Optional[FaceResult]:
        """Detect the primary driver face and landmarks in a BGR frame."""
        if frame_bgr is None or frame_bgr.size == 0:
            return None

        h, w = frame_bgr.shape[:2]
        if self.backend == "mediapipe_tasks" and self._tasks_landmarker is not None:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
            result = self._tasks_landmarker.detect(mp_image)
            if not result.face_landmarks:
                return None
            pts = np.array([(lm.x * w, lm.y * h) for lm in result.face_landmarks[0]], dtype=np.float32)
            return FaceResult(bbox=self._landmarks_to_bbox(pts, w, h), landmarks=pts, backend=self.backend)

        if self.backend == "mediapipe_solutions" and self._solutions_mesh is not None:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            result = self._solutions_mesh.process(rgb)
            if not result.multi_face_landmarks:
                return None
            pts = np.array(
                [(lm.x * w, lm.y * h) for lm in result.multi_face_landmarks[0].landmark],
                dtype=np.float32,
            )
            return FaceResult(bbox=self._landmarks_to_bbox(pts, w, h), landmarks=pts, backend=self.backend)

        # OpenCV Haar Cascade fallback
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        faces = self._haar_cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(80, 80))
        if len(faces) == 0:
            return None
        # Pick largest face (driver closest to camera)
        x, y, fw, fh = max(faces, key=lambda b: b[2] * b[3])
        return FaceResult(bbox=(int(x), int(y), int(x + fw), int(y + fh)), landmarks=None, backend=self.backend)

    def detect_haar_eyes(self, frame_bgr: np.ndarray, face_bbox: Tuple[int, int, int, int]) -> List[Tuple[int, int, int, int]]:
        """Fallback eye boxes inside the upper half of a Haar face bbox."""
        if self._haar_eye_cascade is None:
            self._init_haar()
        x1, y1, x2, y2 = face_bbox
        upper_h = y1 + int((y2 - y1) * 0.58)
        roi = cv2.cvtColor(frame_bgr[y1:upper_h, x1:x2], cv2.COLOR_BGR2GRAY)
        eyes = self._haar_eye_cascade.detectMultiScale(roi, scaleFactor=1.1, minNeighbors=6, minSize=(22, 22))
        boxes = [(x1 + ex, y1 + ey, x1 + ex + ew, y1 + ey + eh) for ex, ey, ew, eh in eyes]
        boxes.sort(key=lambda b: b[0])
        return boxes[:2]

    @staticmethod
    def _landmarks_to_bbox(pts: np.ndarray, w: int, h: int, pad: float = 0.06) -> Tuple[int, int, int, int]:
        x_min, y_min = np.min(pts, axis=0)
        x_max, y_max = np.max(pts, axis=0)
        pw = (x_max - x_min) * pad
        ph = (y_max - y_min) * pad
        return (
            int(max(0, x_min - pw)),
            int(max(0, y_min - ph)),
            int(min(w, x_max + pw)),
            int(min(h, y_max + ph)),
        )

    def close(self) -> None:
        if self._tasks_landmarker is not None:
            try:
                self._tasks_landmarker.close()
            except Exception:
                pass
            self._tasks_landmarker = None
        if self._solutions_mesh is not None:
            try:
                self._solutions_mesh.close()
            except Exception:
                pass
            self._solutions_mesh = None
