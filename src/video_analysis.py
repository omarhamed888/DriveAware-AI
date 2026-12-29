"""Frame sources and analysis shared by uploaded recordings and the local demo."""
from dataclasses import dataclass
from math import ceil, isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import pandas as pd

from .config import ASSETS_DIR, YAWN_DATASET_DIR
from .temporal_analysis import STATE_DROWSY, STATE_WARNING, STATE_UNKNOWN

SAMPLES = YAWN_DATASET_DIR / "dataset_new" / "test"
# Bundled sample montage crops provide a fallback without creating a partial dataset.
PACKAGED_STILLS = (ASSETS_DIR / "demo/awake.jpg", ASSETS_DIR / "demo/yawn.jpg")
DEMO_STILLS = (SAMPLES / "no_yawn/1007.jpg", SAMPLES / "yawn/105.jpg")
if not all(path.is_file() for path in DEMO_STILLS):
    DEMO_STILLS = PACKAGED_STILLS


@dataclass
class VideoResult:
    frames: pd.DataFrame
    events: list
    blinks: int
    yawns: int
    drowsy: int
    flagged: np.ndarray | None
    last_frame: np.ndarray
    backend: str


def demo_frames():
    """Two example stills on an explicit five-second illustrative timeline."""
    images = [cv2.imread(str(path)) for path in DEMO_STILLS]
    if any(image is None for image in images):
        raise ValueError("Sample images are unavailable. Upload a recording instead.")
    for n in range(26):
        yield n / 5, images[int(5 <= n < 22)], (n + 1) / 26


def uploaded_frames(upload, stride: int, seconds: int):
    """Clean up the temporary file even on decoder failure or a cancelled rerun."""
    suffix = Path(upload.name).suffix.lower()
    if suffix not in {".mp4", ".mov", ".mkv", ".avi"}:
        raise ValueError("Choose an MP4, MOV, MKV or AVI file.")
    with TemporaryDirectory(prefix="driveaware-") as folder:
        path = Path(folder) / ("recording" + suffix)
        path.write_bytes(upload.getbuffer())
        capture = cv2.VideoCapture(str(path))
        try:
            if not capture.isOpened():
                raise ValueError("Cannot open this video. Try an H.264 MP4 recording.")
            fps = capture.get(cv2.CAP_PROP_FPS)
            if not isfinite(fps) or not 0 < fps <= 1000:
                raise ValueError("No usable frame rate. Export the clip at a constant frame rate.")
            limit = ceil(fps * seconds)
            count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
            if isfinite(count) and count > 0:
                limit = min(limit, ceil(count))
            for i in range(limit):
                if not capture.grab():
                    break
                if i % stride:
                    continue
                ok, image = capture.retrieve()
                if not ok or image is None:
                    raise ValueError("A frame could not be decoded. Re-export the clip as MP4.")
                yield i / fps, image, (i + 1) / limit
        finally:
            capture.release()


def analyze(engine, source, progress):
    records = []
    flagged = None
    try:
        for ts, frame, fraction in source:
            pred = engine.process_frame(frame, timestamp=ts)
            snap = pred.snapshot
            known = snap.status != STATE_UNKNOWN
            records.append({
                "time_s": round(ts, 3), "status": snap.status,
                "face_detected": pred.face_detected, "reason": snap.reasons[0],
                "risk_score": snap.risk_score if known else None,
                "eye_state": pred.eye_state, "eye_closed_prob": pred.eye_closed_prob if known else None,
                "yawn_state": pred.yawn_state,
                "yawn_prob": pred.yawn_prob if pred.yawn_state != "Unknown" else None,
                "perclos": snap.perclos if known else None, "ear": pred.ear, "mar": pred.mar,
            })
            if flagged is None and snap.status in (STATE_WARNING, STATE_DROWSY):
                flagged = pred.annotated_bgr
            if len(records) % 5 == 1:
                progress(fraction, ts, pred.annotated_bgr)
        if not records:
            raise ValueError("No frames decoded. Try another video.")
        return VideoResult(pd.DataFrame(records), list(engine.temporal.events), snap.blink_count,
                           snap.yawn_event_count, snap.drowsy_event_count, flagged,
                           pred.annotated_bgr, pred.backend)
    finally:
        source.close()
