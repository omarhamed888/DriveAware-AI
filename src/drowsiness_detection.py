"""End-to-end driver drowsiness detection engine for live webcam and video analysis."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .alert_system import AlertSystem
from .config import (
    CUSTOM_CNN_EYE_PATH,
    EFFICIENTNETB0_EYE_PATH,
    EYE_IMG_SIZE,
    MOBILENETV2_EYE_PATH,
    YAWN_CNN_PATH,
    YAWN_IMG_SIZE,
    MonitoringConfig,
)
from .data_preprocessing import preprocess_eye_array, preprocess_yawn_array
from .eye_detection import ExtractedRegions, extract_eye_and_mouth_regions
from .face_detection import FaceDetector, FaceResult
from .temporal_analysis import STATE_DROWSY, STATE_NORMAL, STATE_WARNING, TemporalDrowsinessAnalyzer, TemporalSnapshot


AVAILABLE_EYE_MODEL_PATHS: Dict[str, Tuple[str, Path]] = {
    "mobilenetv2": ("MobileNetV2 (Transfer Learning)", MOBILENETV2_EYE_PATH),
    "custom_cnn": ("Custom CNN (From Scratch)", CUSTOM_CNN_EYE_PATH),
    "efficientnetb0": ("EfficientNetB0 (Transfer Learning)", EFFICIENTNETB0_EYE_PATH),
}


def get_available_models() -> Dict[str, Path]:
    """Return mapping of model keys that actually exist on disk."""
    found = {}
    for key, (_, path) in AVAILABLE_EYE_MODEL_PATHS.items():
        if path.exists():
            found[key] = path
    if YAWN_CNN_PATH.exists():
        found["yawn_cnn"] = YAWN_CNN_PATH
    return found


@dataclass
class FramePrediction:
    """Complete inference result for one frame."""

    annotated_bgr: np.ndarray
    face_detected: bool
    eye_state: str                   # "Open" | "Closed" | "Unknown"
    eye_closed_prob: float           # P(Closed) in [0, 1]
    eye_confidence: float            # Confidence of predicted eye_state
    yawn_state: str                  # "Yawn" | "No Yawn" | "Unknown"
    yawn_prob: float                 # P(Yawn) in [0, 1]
    yawn_confidence: float
    ear: Optional[float]
    mar: Optional[float]
    snapshot: TemporalSnapshot
    alert: dict
    left_eye_preview: Optional[np.ndarray] = None
    right_eye_preview: Optional[np.ndarray] = None
    mouth_preview: Optional[np.ndarray] = None
    backend: str = "opencv_haar"


class DrowsinessDetectorEngine:
    """Combines face/eye/mouth detection, CNN models, temporal analysis, and alerts."""

    def __init__(
        self,
        eye_model_key: str = "mobilenetv2",
        config: MonitoringConfig | None = None,
        use_yawn_model: bool = True,
        eye_model=None,
        yawn_model=None,
    ) -> None:
        self.config = config or MonitoringConfig()
        self.eye_model_key = eye_model_key
        self.eye_model = eye_model
        self.yawn_model = yawn_model
        self.use_yawn_model = use_yawn_model

        self.face_detector = FaceDetector(prefer_mediapipe=True, auto_download=True)
        self.temporal = TemporalDrowsinessAnalyzer(self.config)
        self.alerts = AlertSystem(
            cooldown_seconds=self.config.alert_cooldown_seconds,
            audio_enabled=self.config.audio_enabled,
        )

        if self.eye_model is None or (self.use_yawn_model and self.yawn_model is None):
            self._load_models_from_disk()

    def _load_models_from_disk(self) -> None:
        import tensorflow as tf

        if self.eye_model is None:
            info = AVAILABLE_EYE_MODEL_PATHS.get(self.eye_model_key)
            if info and info[1].exists():
                self.eye_model = tf.keras.models.load_model(str(info[1]), compile=False)
            else:
                # Fall back to whichever trained eye model exists
                for key, (_, path) in AVAILABLE_EYE_MODEL_PATHS.items():
                    if path.exists():
                        self.eye_model_key = key
                        self.eye_model = tf.keras.models.load_model(str(path), compile=False)
                        break

        if self.use_yawn_model and self.yawn_model is None and YAWN_CNN_PATH.exists():
            self.yawn_model = tf.keras.models.load_model(str(YAWN_CNN_PATH), compile=False)

    @property
    def is_eye_model_ready(self) -> bool:
        return self.eye_model is not None

    @property
    def is_yawn_model_ready(self) -> bool:
        return self.yawn_model is not None

    def update_config(self, config: MonitoringConfig) -> None:
        self.config = config
        self.temporal.config = config
        self.alerts.cooldown_seconds = config.alert_cooldown_seconds
        self.alerts.audio_enabled = config.audio_enabled

    def reset_session(self) -> None:
        self.temporal.reset()
        self.alerts.reset()

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        timestamp: Optional[float] = None,
        play_local_audio: bool = False,
        draw_overlay: bool = True,
    ) -> FramePrediction:
        """Analyze one video/webcam frame and return annotated output + metrics."""
        ts = time.monotonic() if timestamp is None else timestamp
        annotated = frame_bgr.copy()

        face: Optional[FaceResult] = self.face_detector.detect(frame_bgr)
        if face is None:
            snapshot = self.temporal.update(ts, eyes_closed=False, is_yawning=False, face_detected=False)
            alert = self.alerts.update(STATE_NORMAL, now=ts, play_local_audio=False)
            if draw_overlay:
                self._draw_hud(annotated, None, None, "Unknown", 0.0, "Unknown", 0.0, snapshot)
            return FramePrediction(
                annotated_bgr=annotated,
                face_detected=False,
                eye_state="Unknown",
                eye_closed_prob=0.0,
                eye_confidence=0.0,
                yawn_state="Unknown",
                yawn_prob=0.0,
                yawn_confidence=0.0,
                ear=None,
                mar=None,
                snapshot=snapshot,
                alert=alert,
                backend=self.face_detector.backend,
            )

        regions: ExtractedRegions = extract_eye_and_mouth_regions(frame_bgr, face, self.face_detector)

        # --- Predict eye state (averaged across both detected eyes) ---
        eye_closed_probs: List[float] = []
        left_prev, right_prev = None, None
        eye_batch = []

        if regions.left_eye_crop is not None:
            proc_l = preprocess_eye_array(regions.left_eye_crop, img_size=EYE_IMG_SIZE, apply_clahe=True, is_bgr=True, normalize=True)
            left_prev = (proc_l * 255.0).astype(np.uint8)
            eye_batch.append(proc_l)
        if regions.right_eye_crop is not None:
            proc_r = preprocess_eye_array(regions.right_eye_crop, img_size=EYE_IMG_SIZE, apply_clahe=True, is_bgr=True, normalize=True)
            right_prev = (proc_r * 255.0).astype(np.uint8)
            eye_batch.append(proc_r)

        if self.eye_model is not None and eye_batch:
            batch_np = np.stack(eye_batch, axis=0)
            # Model outputs P(Open) because class 0 = Closed, class 1 = Open
            p_open_arr = self.eye_model(batch_np, training=False).numpy().reshape(-1)
            eye_closed_probs = [float(1.0 - p) for p in p_open_arr]
            eye_closed_prob = float(np.mean(eye_closed_probs))
            eye_state = "Closed" if eye_closed_prob >= self.config.eye_closed_threshold else "Open"
            eye_confidence = eye_closed_prob if eye_state == "Closed" else (1.0 - eye_closed_prob)
            eyes_closed = eye_closed_prob >= self.config.eye_closed_threshold
            # Optional conservative fusion with geometric EAR to cut IR->RGB false positives
            if self.config.use_ear_fusion and regions.ear is not None:
                if regions.ear > self.config.ear_closed_threshold + 0.07 and eye_closed_prob < 0.85:
                    eyes_closed = False
                    eye_state = "Open"
                    eye_confidence = max(0.5, 1.0 - eye_closed_prob)
                elif regions.ear < self.config.ear_closed_threshold - 0.04 and eye_closed_prob > 0.35:
                    eyes_closed = True
                    eye_state = "Closed"
                    eye_confidence = max(eye_closed_prob, 0.65)
        else:
            eye_closed_prob = 0.0
            eye_state = "Unknown"
            eye_confidence = 0.0
            eyes_closed = False

        # --- Predict yawning state ---
        # Note: Yawn-Eye dataset images (`yawn`/`no_yawn`) show the driver's head & face
        # (not tight mouth-only crops), so we send a padded face crop to match the training domain.
        mouth_prev = None
        face_for_yawn = None
        if face is not None:
            fh, fw = frame_bgr.shape[:2]
            x1, y1, x2, y2 = face.bbox
            bw, bh = x2 - x1, y2 - y1
            px, py = int(bw * 0.35), int(bh * 0.30)
            fx1, fy1 = max(0, x1 - px), max(0, y1 - py)
            fx2, fy2 = min(fw, x2 + px), min(fh, y2 + py)
            if fx2 - fx1 >= 24 and fy2 - fy1 >= 24:
                face_for_yawn = frame_bgr[fy1:fy2, fx1:fx2]

        if regions.mouth_crop is not None:
            mouth_prev = cv2.cvtColor(cv2.resize(regions.mouth_crop, (96, 96)), cv2.COLOR_BGR2RGB)

        if face_for_yawn is not None:
            proc_m = preprocess_yawn_array(face_for_yawn, img_size=YAWN_IMG_SIZE, is_bgr=True, normalize=True)
        elif regions.mouth_crop is not None:
            proc_m = preprocess_yawn_array(regions.mouth_crop, img_size=YAWN_IMG_SIZE, is_bgr=True, normalize=True)
        else:
            proc_m = None

        if self.yawn_model is not None and proc_m is not None:
            # Model outputs P(Yawn) because class 0 = No Yawn, class 1 = Yawn
            yawn_prob = float(self.yawn_model(np.expand_dims(proc_m, axis=0), training=False).numpy()[0, 0])
            is_yawning = yawn_prob >= self.config.yawn_threshold
            if self.config.use_ear_fusion and regions.mar is not None:
                if regions.mar > self.config.mar_yawn_threshold and yawn_prob > 0.35:
                    is_yawning = True
                elif regions.mar < 0.25 and yawn_prob < 0.85:
                    is_yawning = False
            yawn_state = "Yawn" if is_yawning else "No Yawn"
            yawn_confidence = yawn_prob if is_yawning else (1.0 - yawn_prob)
        else:
            yawn_prob = 0.0
            is_yawning = False
            yawn_state = "Unknown"
            yawn_confidence = 0.0

        # --- Temporal analysis & alert state ---
        snapshot = self.temporal.update(ts, eyes_closed=eyes_closed, is_yawning=is_yawning, face_detected=True)
        alert = self.alerts.update(snapshot.status, now=ts, play_local_audio=play_local_audio)

        if draw_overlay:
            self._draw_hud(annotated, face, regions, eye_state, eye_confidence, yawn_state, yawn_confidence, snapshot)

        return FramePrediction(
            annotated_bgr=annotated,
            face_detected=True,
            eye_state=eye_state,
            eye_closed_prob=round(eye_closed_prob, 3),
            eye_confidence=round(eye_confidence, 3),
            yawn_state=yawn_state,
            yawn_prob=round(yawn_prob, 3),
            yawn_confidence=round(yawn_confidence, 3),
            ear=regions.ear,
            mar=regions.mar,
            snapshot=snapshot,
            alert=alert,
            left_eye_preview=left_prev,
            right_eye_preview=right_prev,
            mouth_preview=mouth_prev,
            backend=self.face_detector.backend,
        )

    @staticmethod
    def _status_color_bgr(status: str) -> Tuple[int, int, int]:
        if status == STATE_DROWSY:
            return (68, 68, 239)     # Red
        if status == STATE_WARNING:
            return (11, 158, 245)    # Amber
        return (129, 185, 16)        # Emerald

    def _draw_hud(
        self,
        frame: np.ndarray,
        face: Optional[FaceResult],
        regions: Optional[ExtractedRegions],
        eye_state: str,
        eye_conf: float,
        yawn_state: str,
        yawn_conf: float,
        snapshot: TemporalSnapshot,
    ) -> None:
        """Render clean automotive-style HUD overlays onto the BGR frame."""
        h, w = frame.shape[:2]
        status_bgr = self._status_color_bgr(snapshot.status)

        if face is not None:
            x1, y1, x2, y2 = face.bbox
            cv2.rectangle(frame, (x1, y1), (x2, y2), status_bgr, 2)

        if regions is not None:
            eye_bgr = (68, 68, 239) if eye_state == "Closed" else (238, 211, 34)  # Red / Cyan
            for bbox in (regions.left_eye_bbox, regions.right_eye_bbox):
                if bbox is not None:
                    cv2.rectangle(frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), eye_bgr, 2)
            if regions.mouth_bbox is not None:
                m_bgr = (11, 158, 245) if yawn_state == "Yawn" else (246, 130, 59)  # Amber / Blue
                cv2.rectangle(frame, (regions.mouth_bbox[0], regions.mouth_bbox[1]), (regions.mouth_bbox[2], regions.mouth_bbox[3]), m_bgr, 2)

        # Semi-transparent top status banner
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 48), (15, 23, 42), -1)
        cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

        # Status pill
        cv2.rectangle(frame, (12, 9), (146, 39), status_bgr, -1)
        cv2.putText(frame, snapshot.status, (24, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

        info_text = f"Eyes: {eye_state} ({eye_conf*100:.0f}%)  |  Mouth: {yawn_state} ({yawn_conf*100:.0f}%)  |  Risk: {snapshot.risk_score:.0f}%"
        cv2.putText(frame, info_text, (162, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (235, 242, 252), 1, cv2.LINE_AA)

        if snapshot.status == STATE_DROWSY:
            cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (68, 68, 239), 6)
            banner_w = min(w - 40, 520)
            bx1 = (w - banner_w) // 2
            cv2.rectangle(frame, (bx1, h - 62), (bx1 + banner_w, h - 18), (40, 40, 210), -1)
            cv2.putText(frame, "DROWSINESS DETECTED — TAKE A BREAK!", (bx1 + 20, h - 33), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2, cv2.LINE_AA)

    def close(self) -> None:
        self.face_detector.close()
