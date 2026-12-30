"""FastAPI interface for the original DriveAware detection engine."""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import base64
import io
import json
import time
from contextlib import closing
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, model_validator

from src.config import (
    ASSETS_DIR, DATASET_SUMMARY_PATH, EVALUATION_RESULTS_PATH, FACE_LANDMARKER_MODEL_PATH,
    MRL_DATASET_DIR, PLOTS_DIR, ROOT_DIR, TRAINING_HISTORY_DIR, YAWN_DATASET_DIR, MonitoringConfig,
)
from src.drowsiness_detection import AVAILABLE_EYE_MODEL_PATHS, DrowsinessDetectorEngine, get_available_models
from src.video_analysis import DEMO_STILLS, analyze, demo_frames, uploaded_frames

app = FastAPI(title="DriveAware AI")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
                   allow_methods=["*"], allow_headers=["*"])
app.mount("/plots", StaticFiles(directory=PLOTS_DIR), name="plots")
app.mount("/assets", StaticFiles(directory=ASSETS_DIR), name="assets")
app.mount("/static", StaticFiles(directory=ROOT_DIR / "static"), name="static")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


@app.get("/api/info")
def info():
    models = get_available_models()
    return {
        "models": [{"key": k, "name": name, "available": k in models}
                   for k, (name, _) in AVAILABLE_EYE_MODEL_PATHS.items() if k in models],
        "components": {
            "MobileNetV2": "mobilenetv2" in models, "Custom CNN": "custom_cnn" in models,
            "Yawn CNN": "yawn_cnn" in models, "MediaPipe": FACE_LANDMARKER_MODEL_PATH.is_file(),
        },
        "results": read_json(EVALUATION_RESULTS_PATH),
        "datasets": read_json(DATASET_SUMMARY_PATH),
        "histories": {p.stem.removeprefix("history_"): read_json(p) for p in TRAINING_HISTORY_DIR.glob("history_*.json")},
        "local_datasets": {"mrl_eye": MRL_DATASET_DIR.exists(), "yawn_eye": YAWN_DATASET_DIR.exists()},
        "demo_available": all(p.is_file() for p in DEMO_STILLS),
        "plots": [p.name for p in PLOTS_DIR.glob("*.png")],
    }


class Settings(BaseModel):
    model: str = "mobilenetv2"
    eye_closed_threshold: float = Field(0.5, ge=0.3, le=0.85)
    yawn_threshold: float = Field(0.55, ge=0.35, le=0.85)
    use_ear_fusion: bool = True
    eye_warning_seconds: float = Field(0.9, ge=0.5, le=2.5)
    eye_drowsy_seconds: float = Field(1.8, ge=1, le=4)
    alert_cooldown_seconds: float = Field(5, ge=2, le=15)
    audio_enabled: bool = True

    @model_validator(mode="after")
    def check_times(self):
        if self.eye_drowsy_seconds <= self.eye_warning_seconds:
            raise ValueError("Drowsy time must exceed warning time.")
        return self


@lru_cache(maxsize=8)
def load_predictor(path, modified):
    import tensorflow as tf
    model = tf.keras.models.load_model(path, compile=False)

    @tf.function(input_signature=[tf.TensorSpec([None, *model.input_shape[1:]], tf.float32)])
    def predict(batch):
        return model(batch, training=False)

    predict(tf.zeros([1, *model.input_shape[1:]]))
    return lambda batch, training=False: predict(batch)


def build_engine(settings):
    models = get_available_models()
    if settings.model not in AVAILABLE_EYE_MODEL_PATHS or settings.model not in models:
        raise ValueError("Selected eye model is missing.")
    def load(path):
        return load_predictor(str(path), path.stat().st_mtime_ns)
    cfg = MonitoringConfig(**settings.model_dump(exclude={"model"}))
    return DrowsinessDetectorEngine(settings.model, cfg, use_yawn_model="yawn_cnn" in models,
        eye_model=load(models[settings.model]),
        yawn_model=load(models["yawn_cnn"]) if "yawn_cnn" in models else None)


def image_url(image, rgb=False):
    if image is None:
        return None
    if rgb and image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", image)
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode() if ok else None


def live_prediction(engine, raw, timestamp):
    frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Invalid camera frame.")
    pred = engine.process_frame(frame, timestamp=timestamp)
    return {
        "image": image_url(pred.annotated_bgr), "snapshot": asdict(pred.snapshot),
        "eye_state": pred.eye_state, "yawn_state": pred.yawn_state, "backend": pred.backend,
        "face_detected": pred.face_detected, "alert": pred.alert,
        "previews": [image_url(x, rgb=True) for x in (pred.left_eye_preview, pred.right_eye_preview, pred.mouth_preview)],
    }


@app.websocket("/ws/live")
async def live(ws: WebSocket):
    await ws.accept()
    engine = None
    try:
        settings = Settings(**await ws.receive_json())
        engine = await run_in_threadpool(build_engine, settings)
        await ws.send_json({"ready": True})
        start = time.monotonic()
        while True:
            raw = await ws.receive_bytes()
            if len(raw) > 2_000_000:
                raise ValueError("Camera frame is too large.")
            result = await run_in_threadpool(live_prediction, engine, raw, time.monotonic() - start)
            await ws.send_json(result)
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        try:
            await ws.send_json({"error": str(exc)})
            await ws.close(code=1011)
        except (RuntimeError, WebSocketDisconnect):
            pass
    finally:
        if engine is not None:
            await run_in_threadpool(engine.close)


class UploadedRecording(io.BytesIO):
    def __init__(self, data, name):
        super().__init__(data)
        self.name = name


def video_report(settings, upload, stride, seconds):    
    with closing(build_engine(settings)) as engine:
        source = uploaded_frames(upload, stride, seconds) if upload else demo_frames()
        report = analyze(engine, source, lambda *_: None)
    df = report.frames
    label = ("Uploaded video" if upload else "Sample stills") + " · " + settings.model
    return {
        "rows": json.loads(df.to_json(orient="records")), "events": report.events,
        "blinks": report.blinks, "yawns": report.yawns, "drowsy": report.drowsy,
        "image": image_url(report.flagged if report.flagged is not None else report.last_frame),
        "flagged": report.flagged is not None, "backend": report.backend, "source": label,
        "csv": df.assign(source=label, backend=report.backend).to_csv(index=False),
    }


@app.post("/api/video")
def video(file: UploadFile | None = File(None), model: str = Form("mobilenetv2"),
          fusion: bool = Form(True), stride: int = Form(3, ge=1, le=10),
          seconds: int = Form(45, ge=5, le=180)):
    try:
        settings = Settings(model=model, use_ear_fusion=fusion, audio_enabled=False)
        upload = None
        if file:
            data = file.file.read(200 * 1024 * 1024 + 1)
            if len(data) > 200 * 1024 * 1024:
                raise ValueError("Choose a recording under 200 MB.")
            upload = UploadedRecording(data, file.filename or "recording.mp4")
        elif not all(p.is_file() for p in DEMO_STILLS):
            raise ValueError("Sample images are missing. Upload a video or restore the dataset.")
        return video_report(settings, upload, stride, seconds)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(500, str(exc)) from exc
    finally:
        if file:
            file.file.close()


@app.post("/api/datasets/rescan")
def rescan():
    from src.dataset_loader import generate_dataset_summary_and_plots, scan_mrl_dataset, scan_yawn_dataset
    mrl, rgb = scan_mrl_dataset(), scan_yawn_dataset()
    if not mrl["exists"] or not rgb["exists"]:
        raise HTTPException(400, "Restore both datasets before rescanning. Saved counts were kept.")
    generate_dataset_summary_and_plots(mrl, rgb)
    return info()


# After npm run build, FastAPI can serve the complete application on one port.
dist = ROOT_DIR / "frontend" / "dist"
if dist.is_dir():
    app.mount("/", StaticFiles(directory=dist, html=True), name="frontend")
