"""Eye and mouth region extraction + geometric EAR/MAR cues from MediaPipe landmarks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from .face_detection import FaceDetector, FaceResult

# MediaPipe FaceMesh / FaceLandmarker 468/478 landmark indices
LEFT_EYE_CONTOUR = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_CONTOUR = [362, 385, 387, 263, 373, 380]

# Extended eye-region indices (captures eyelid crease + brow rim, matching MRL Eye crops)
LEFT_EYE_REGION = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
RIGHT_EYE_REGION = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]

# Mouth indices (outer lips & jaw margin for yawning)
MOUTH_REGION = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95, 78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 0, 267, 269, 270, 409, 37, 39, 40, 185]

# MAR landmark indices: corners (61, 291), vertical inner lips (13,14), (82,87), (312,317)
MAR_CORNERS = (61, 291)
MAR_VERTICAL_PAIRS = [(13, 14), (82, 87), (312, 317)]


@dataclass
class ExtractedRegions:
    """Cropped eye & mouth ROIs alongside bounding boxes and optional EAR/MAR ratios."""

    left_eye_crop: Optional[np.ndarray]
    right_eye_crop: Optional[np.ndarray]
    mouth_crop: Optional[np.ndarray]
    left_eye_bbox: Optional[Tuple[int, int, int, int]]
    right_eye_bbox: Optional[Tuple[int, int, int, int]]
    mouth_bbox: Optional[Tuple[int, int, int, int]]
    ear: Optional[float]          # Average Eye Aspect Ratio (None if Haar fallback)
    mar: Optional[float]          # Mouth Aspect Ratio (None if Haar fallback)


def _dist(p1: np.ndarray, p2: np.ndarray) -> float:
    return float(np.linalg.norm(p1 - p2))


def compute_ear(landmarks: np.ndarray, indices: list[int]) -> float:
    """Compute Eye Aspect Ratio: (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)."""
    p1, p2, p3, p4, p5, p6 = [landmarks[i] for i in indices]
    horiz = _dist(p1, p4)
    if horiz < 1e-6:
        return 0.0
    return (_dist(p2, p6) + _dist(p3, p5)) / (2.0 * horiz)


def compute_mar(landmarks: np.ndarray) -> float:
    """Compute Mouth Aspect Ratio from inner lip landmarks."""
    horiz = _dist(landmarks[MAR_CORNERS[0]], landmarks[MAR_CORNERS[1]])
    if horiz < 1e-6:
        return 0.0
    vertical = sum(_dist(landmarks[a], landmarks[b]) for a, b in MAR_VERTICAL_PAIRS) / len(MAR_VERTICAL_PAIRS)
    return vertical / horiz


def _square_crop_bbox(
    pts: np.ndarray,
    frame_w: int,
    frame_h: int,
    scale_pad: float = 1.65,
    min_size: int = 28,
) -> Tuple[int, int, int, int]:
    """Compute a padded square bounding box around landmarks to match MRL eye crop geometry."""
    x_min, y_min = np.min(pts, axis=0)
    x_max, y_max = np.max(pts, axis=0)
    cx = (x_min + x_max) * 0.5
    cy = (y_min + y_max) * 0.5
    side = max(x_max - x_min, y_max - y_min, float(min_size)) * scale_pad
    half = side * 0.5
    x1 = int(max(0, round(cx - half)))
    y1 = int(max(0, round(cy - half)))
    x2 = int(min(frame_w, round(cx + half)))
    y2 = int(min(frame_h, round(cy + half)))
    return (x1, y1, x2, y2)


def _safe_crop(frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> Optional[np.ndarray]:
    x1, y1, x2, y2 = bbox
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    return frame[y1:y2, x1:x2].copy()


def extract_eye_and_mouth_regions(
    frame_bgr: np.ndarray,
    face: FaceResult,
    detector: Optional[FaceDetector] = None,
) -> ExtractedRegions:
    """Extract left/right eye crops and mouth/lower-face crop from a detected face."""
    h, w = frame_bgr.shape[:2]

    if face.landmarks is not None and len(face.landmarks) >= 468:
        lm = face.landmarks

        left_bbox = _square_crop_bbox(lm[LEFT_EYE_REGION], w, h, scale_pad=1.60, min_size=28)
        right_bbox = _square_crop_bbox(lm[RIGHT_EYE_REGION], w, h, scale_pad=1.60, min_size=28)
        mouth_bbox = _square_crop_bbox(lm[MOUTH_REGION], w, h, scale_pad=1.55, min_size=48)

        left_ear = compute_ear(lm, LEFT_EYE_CONTOUR)
        right_ear = compute_ear(lm, RIGHT_EYE_CONTOUR)
        ear = (left_ear + right_ear) * 0.5
        mar = compute_mar(lm)

        return ExtractedRegions(
            left_eye_crop=_safe_crop(frame_bgr, left_bbox),
            right_eye_crop=_safe_crop(frame_bgr, right_bbox),
            mouth_crop=_safe_crop(frame_bgr, mouth_bbox),
            left_eye_bbox=left_bbox,
            right_eye_bbox=right_bbox,
            mouth_bbox=mouth_bbox,
            ear=round(ear, 3),
            mar=round(mar, 3),
        )

    # OpenCV Haar fallback (geometric approximation inside face bbox)
    x1, y1, x2, y2 = face.bbox
    fw, fh = x2 - x1, y2 - y1
    eye_boxes = detector.detect_haar_eyes(frame_bgr, face.bbox) if detector else []

    if len(eye_boxes) >= 2:
        left_bbox, right_bbox = eye_boxes[0], eye_boxes[1]
    elif len(eye_boxes) == 1:
        left_bbox, right_bbox = eye_boxes[0], None
    else:
        left_bbox = (x1 + int(fw * 0.14), y1 + int(fh * 0.24), x1 + int(fw * 0.44), y1 + int(fh * 0.46))
        right_bbox = (x1 + int(fw * 0.56), y1 + int(fh * 0.24), x1 + int(fw * 0.86), y1 + int(fh * 0.46))

    mouth_bbox = (x1 + int(fw * 0.20), y1 + int(fh * 0.62), x1 + int(fw * 0.80), y1 + int(fh * 0.96))

    return ExtractedRegions(
        left_eye_crop=_safe_crop(frame_bgr, left_bbox) if left_bbox else None,
        right_eye_crop=_safe_crop(frame_bgr, right_bbox) if right_bbox else None,
        mouth_crop=_safe_crop(frame_bgr, mouth_bbox),
        left_eye_bbox=left_bbox,
        right_eye_bbox=right_bbox,
        mouth_bbox=mouth_bbox,
        ear=None,
        mar=None,
    )
