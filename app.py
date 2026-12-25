"""DriveAware AI — Modern Automotive Driver Drowsiness Detection Dashboard.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.alert_system import AlertSystem
from src.config import (
    ALERT_WAV_PATH,
    CUSTOM_CNN_EYE_PATH,
    DATASET_SUMMARY_PATH,
    EFFICIENTNETB0_EYE_PATH,
    EVALUATION_RESULTS_PATH,
    FACE_LANDMARKER_MODEL_PATH,
    MOBILENETV2_EYE_PATH,
    MRL_DATASET_DIR,
    PLOTS_DIR,
    ROOT_DIR,
    STYLES_CSS_PATH,
    YAWN_CNN_PATH,
    YAWN_DATASET_DIR,
    MonitoringConfig,
)
from src.dataset_loader import generate_dataset_summary_and_plots, load_dataset_summary
from src.drowsiness_detection import AVAILABLE_EYE_MODEL_PATHS, DrowsinessDetectorEngine, get_available_models
from src.evaluation import load_evaluation_results
from src.temporal_analysis import STATE_DROWSY, STATE_NORMAL, STATE_WARNING

# ---------------------------------------------------------------------------
# Page setup & dark automotive theme CSS
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="DriveAware AI — Driver Drowsiness Detection",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _inject_css() -> None:
    if STYLES_CSS_PATH.exists():
        css = STYLES_CSS_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


_inject_css()

NAV_ITEMS = [
    "🏠 Home Dashboard",
    "📷 Live Monitoring",
    "🎞️ Video Analysis",
    "📊 Model Performance",
    "🗂️ Dataset Overview",
    "ℹ️ About Project",
]

if "nav_page" not in st.session_state:
    st.session_state["nav_page"] = NAV_ITEMS[0]

if "team_members" not in st.session_state:
    st.session_state["team_members"] = [
        {"name": "Team Member 1", "role": "CNN Architecture & Training", "id": "ID: 2024XXXX"},
        {"name": "Team Member 2", "role": "Transfer Learning & Evaluation", "id": "ID: 2024XXXX"},
        {"name": "Team Member 3", "role": "Computer Vision & MediaPipe", "id": "ID: 2024XXXX"},
        {"name": "Team Member 4", "role": "UI/UX & Temporal Alert System", "id": "ID: 2024XXXX"},
    ]


# ---------------------------------------------------------------------------
# Cached resource loaders
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_keras_model_cached(model_path_str: str):
    import tensorflow as tf

    return tf.keras.models.load_model(model_path_str, compile=False)


def _resolve_asset(rel_or_abs: Optional[str]) -> Optional[Path]:
    if not rel_or_abs:
        return None
    p = Path(rel_or_abs)
    if p.exists():
        return p
    candidate = ROOT_DIR / rel_or_abs
    return candidate if candidate.exists() else None


def _status_banner_html(status: str, subtitle: str = "") -> str:
    cls = {
        STATE_NORMAL: "status-normal",
        STATE_WARNING: "status-warning",
        STATE_DROWSY: "status-drowsy",
    }.get(status, "status-normal")
    icon = {
        STATE_NORMAL: "●",
        STATE_WARNING: "▲",
        STATE_DROWSY: "■",
    }.get(status, "●")
    sub_html = f'<div style="font-size:0.82rem;font-weight:500;opacity:0.9;margin-top:0.2rem;">{subtitle}</div>' if subtitle else ""
    return f'<div class="status-banner {cls}">{icon} DRIVER STATUS: {status}{sub_html}</div>'


def _risk_bar_html(score: float) -> str:
    score_c = max(0.0, min(100.0, score))
    if score_c >= 65:
        color = "linear-gradient(90deg,#f59e0b,#ef4444)"
    elif score_c >= 30:
        color = "linear-gradient(90deg,#22d3ee,#f59e0b)"
    else:
        color = "linear-gradient(90deg,#10b981,#22d3ee)"
    return (
        f'<div style="display:flex;justify-content:space-between;font-size:0.82rem;color:#cbd5e1;font-weight:600;">'
        f'<span>Fatigue Risk Score</span><span>{score_c:.0f} / 100</span></div>'
        f'<div class="risk-track"><div class="risk-fill" style="width:{score_c:.1f}%;background:{color};"></div></div>'
    )


def _metric_card(label: str, value: str, sub: str = "") -> str:
    return (
        f'<div class="da-card">'
        f'<div class="da-card-label">{label}</div>'
        f'<div class="da-card-value">{value}</div>'
        f'<div class="da-card-sub">{sub}</div>'
        f'</div>'
    )


def _missing_models_notice() -> None:
    st.warning(
        "Trained CNN model files were not found in `models/`. "
        "Train them first with the real datasets using the command below:"
    )
    st.code(
        "python -m src.train --model all --epochs-custom 8 --epochs-mobilenet 5 --finetune-epochs 3 --epochs-yawn 14",
        language="bash",
    )


# ---------------------------------------------------------------------------
# Sidebar navigation & global status
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div class="brand-box">
          <div class="brand-title">Drive<span>Aware</span> AI</div>
          <div class="brand-sub">CNN Driver Drowsiness Monitoring</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    page = st.radio(
        "Navigation",
        NAV_ITEMS,
        index=NAV_ITEMS.index(st.session_state["nav_page"]),
        label_visibility="collapsed",
    )
    st.session_state["nav_page"] = page

    available_models = get_available_models()
    st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
    st.markdown("<div class='da-card-label'>System Readiness</div>", unsafe_allow_html=True)

    status_rows = [
        ("Custom CNN", "custom_cnn" in available_models),
        ("MobileNetV2", "mobilenetv2" in available_models),
        ("Yawn CNN", "yawn_cnn" in available_models),
        ("MediaPipe Model", FACE_LANDMARKER_MODEL_PATH.exists()),
        ("MRL Dataset", MRL_DATASET_DIR.exists()),
        ("Yawn Dataset", YAWN_DATASET_DIR.exists()),
    ]
    for name, ok in status_rows:
        pill = '<span class="pill-ready">READY</span>' if ok else '<span class="pill-missing">MISSING</span>'
        st.markdown(
            f"<div style='display:flex;justify-content:space-between;align-items:center;"
            f"font-size:0.82rem;padding:0.24rem 0;border-bottom:1px solid rgba(148,163,184,0.08);'>"
            f"<span style='color:#cbd5e1;'>{name}</span>{pill}</div>",
            unsafe_allow_html=True,
        )

    st.markdown(
        "<div style='margin-top:1.1rem;font-size:0.74rem;color:#64748b;line-height:1.4;'>"
        "University Deep Learning Project<br>TensorFlow · OpenCV · MediaPipe · Streamlit"
        "</div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# A. Home Dashboard
# ---------------------------------------------------------------------------
def render_home() -> None:
    st.markdown(
        """
        <div class="hero-card">
          <div class="hero-badge">AI Automotive Safety Suite</div>
          <h1 class="hero-title">DriveAware <span style="color:#22d3ee;">AI</span></h1>
          <p class="hero-desc">
            Real-time driver drowsiness detection powered by Computer Vision, MediaPipe facial
            landmarks, and Convolutional Neural Networks. Analyzes eye closure (Open vs. Closed)
            and sustained yawning across time to issue intelligent audio and visual warnings
            without false alarms from normal blinks.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    eval_results = load_evaluation_results()
    ds_summary = load_dataset_summary()
    mrl_total = ds_summary.get("mrl_eye", {}).get("total_images", 0)
    yawn_total = ds_summary.get("yawn_eye", {}).get("total_images", 0)

    best_eye_acc = "—"
    best_eye_name = "Not trained yet"
    for k, label in [("mobilenetv2_eye", "MobileNetV2"), ("custom_cnn_eye", "Custom CNN"), ("efficientnetb0_eye", "EfficientNetB0")]:
        if k in eval_results:
            acc = eval_results[k]["accuracy"] * 100.0
            if best_eye_acc == "—" or acc > float(best_eye_acc.rstrip("%")):
                best_eye_acc = f"{acc:.2f}%"
                best_eye_name = f"{label} (Subject-Disjoint)"

    yawn_acc = f"{eval_results['yawn_cnn']['accuracy']*100:.2f}%" if "yawn_cnn" in eval_results else "—"
    yawn_sub = "Yawn vs. No Yawn Test" if "yawn_cnn" in eval_results else "Not trained yet"

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(_metric_card("Eye Models Ready", f"{sum(k in available_models for k in ('custom_cnn','mobilenetv2','efficientnetb0'))} / 3", "Custom CNN · MobileNetV2 · EffNet"), unsafe_allow_html=True)
    with c2:
        st.markdown(_metric_card("Best Eye Accuracy", best_eye_acc, best_eye_name), unsafe_allow_html=True)
    with c3:
        st.markdown(_metric_card("Yawn CNN Accuracy", yawn_acc, yawn_sub), unsafe_allow_html=True)
    with c4:
        st.markdown(_metric_card("Indexed Images", f"{(mrl_total + yawn_total):,}" if (mrl_total + yawn_total) else "—", f"MRL: {mrl_total:,} · Yawn: {yawn_total:,}"), unsafe_allow_html=True)

    st.markdown('<div class="section-title">Core Capabilities</div>', unsafe_allow_html=True)
    f1, f2, f3 = st.columns(3)
    with f1:
        st.markdown(
            '<div class="da-card">'
            '<div class="feature-title">👁️ Dual-Model Eye Classification</div>'
            '<p class="feature-text">Benchmarks a from-scratch Custom CNN against fine-tuned MobileNetV2 '
            'with subject-disjoint splits to eliminate driver identity leakage.</p></div>',
            unsafe_allow_html=True,
        )
    with f2:
        st.markdown(
            '<div class="da-card">'
            '<div class="feature-title">🥱 Yawning & IR-to-RGB Alignment</div>'
            '<p class="feature-text">Dedicated RGB yawning CNN combined with CLAHE luminance normalization '
            'to bridge MRL near-infrared training crops with live webcam video.</p></div>',
            unsafe_allow_html=True,
        )
    with f3:
        st.markdown(
            '<div class="da-card">'
            '<div class="feature-title">⏱️ Temporal Alert Intelligence</div>'
            '<p class="feature-text">Time-based NORMAL / WARNING / DROWSY state machine ignores brief '
            'natural blinks (&lt;0.45s) and suppresses repetitive audio alerts via cooldowns.</p></div>',
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-title">Quick Navigation</div>', unsafe_allow_html=True)
    q1, q2, q3, q4 = st.columns(4)
    if q1.button("📷 Open Live Monitoring", width="stretch"):
        st.session_state["nav_page"] = NAV_ITEMS[1]
        st.rerun()
    if q2.button("🎞️ Analyze Uploaded Video", width="stretch"):
        st.session_state["nav_page"] = NAV_ITEMS[2]
        st.rerun()
    if q3.button("📊 View Model Performance", width="stretch"):
        st.session_state["nav_page"] = NAV_ITEMS[3]
        st.rerun()
    if q4.button("🗂️ Explore Datasets", width="stretch"):
        st.session_state["nav_page"] = NAV_ITEMS[4]
        st.rerun()

    st.markdown('<div class="section-title">How Inference Bridges IR Training & RGB Webcams</div>', unsafe_allow_html=True)
    st.info(
        "**Domain Adaptation Pipeline:** Because the MRL Eye Dataset contains cropped near-infrared "
        "(grayscale) eye images rather than full faces, DriveAware AI uses MediaPipe FaceLandmarker "
        "to locate facial landmarks, extracts padded square eye regions, converts them to luminance, "
        "applies local **CLAHE contrast equalization**, and stacks them into a 3-channel tensor before "
        "CNN prediction. Optional Eye/Mouth Aspect Ratio (EAR/MAR) gating further stabilizes real-time alerts."
    )


# ---------------------------------------------------------------------------
# B. Live Monitoring
# ---------------------------------------------------------------------------
def _build_engine(eye_key: str, cfg: MonitoringConfig) -> DrowsinessDetectorEngine:
    eye_info = AVAILABLE_EYE_MODEL_PATHS.get(eye_key)
    eye_model = load_keras_model_cached(str(eye_info[1])) if (eye_info and eye_info[1].exists()) else None
    yawn_model = load_keras_model_cached(str(YAWN_CNN_PATH)) if YAWN_CNN_PATH.exists() else None
    return DrowsinessDetectorEngine(
        eye_model_key=eye_key,
        config=cfg,
        use_yawn_model=True,
        eye_model=eye_model,
        yawn_model=yawn_model,
    )


def render_live_monitoring() -> None:
    st.markdown("## 📷 Live Driver Monitoring")
    st.caption("Real-time webcam drowsiness detection with MediaPipe landmark tracking, temporal blink filtering, and audio/visual alerts.")

    eye_options = [k for k in ("mobilenetv2", "custom_cnn", "efficientnetb0") if k in available_models]
    if not eye_options:
        _missing_models_notice()
        return

    with st.expander("⚙️ Monitoring Settings & Thresholds", expanded=False):
        sc1, sc2, sc3, sc4 = st.columns(4)
        selected_eye = sc1.selectbox(
            "Eye Classifier Model",
            options=eye_options,
            format_func=lambda k: AVAILABLE_EYE_MODEL_PATHS[k][0],
        )
        camera_index = sc2.number_input("Webcam Device Index", min_value=0, max_value=5, value=0, step=1)
        audio_enabled = sc3.toggle("Enable Audio Alerts", value=True)
        use_ear_fusion = sc4.toggle("EAR/MAR Fusion Guard", value=True, help="Combines CNN predictions with geometric landmark cues to reduce lighting false positives.")

        tc1, tc2, tc3, tc4 = st.columns(4)
        eye_thresh = tc1.slider("Eye Closed Prob Threshold", 0.30, 0.85, 0.50, 0.05)
        yawn_thresh = tc2.slider("Yawn Prob Threshold", 0.35, 0.85, 0.55, 0.05)
        warn_sec = tc3.slider("WARNING Closed Time (s)", 0.5, 2.5, 0.9, 0.1)
        drowsy_sec = tc4.slider("DROWSY Closed Time (s)", 1.0, 4.0, 1.8, 0.1)
        cooldown_sec = st.slider("Alert Cooldown (seconds)", 2.0, 15.0, 5.0, 0.5)

    cfg = MonitoringConfig(
        eye_closed_threshold=eye_thresh,
        yawn_threshold=yawn_thresh,
        use_ear_fusion=use_ear_fusion,
        eye_warning_seconds=warn_sec,
        eye_drowsy_seconds=max(drowsy_sec, warn_sec + 0.3),
        alert_cooldown_seconds=cooldown_sec,
        audio_enabled=audio_enabled,
    )

    if "live_running" not in st.session_state:
        st.session_state["live_running"] = False

    b1, b2, b3 = st.columns([1.2, 1.2, 3.6])
    if b1.button("▶ Start Webcam", width="stretch", disabled=st.session_state["live_running"]):
        st.session_state["live_running"] = True
        st.rerun()
    if b2.button("⏹ Stop Webcam", width="stretch", disabled=not st.session_state["live_running"]):
        st.session_state["live_running"] = False
        st.rerun()
    if b3.button("🔔 Test Alert Sound", width="content"):
        AlertSystem(cooldown_seconds=0.0, audio_enabled=audio_enabled).update(STATE_DROWSY, play_local_audio=True)
        if audio_enabled and ALERT_WAV_PATH.exists():
            st.audio(str(ALERT_WAV_PATH), format="audio/wav", autoplay=True)

    col_feed, col_panel = st.columns([1.65, 1.0])
    feed_box = col_feed.empty()
    status_box = col_panel.empty()
    risk_box = col_panel.empty()
    metrics_box = col_panel.empty()
    crops_box = col_panel.empty()
    audio_box = st.empty()

    if not st.session_state["live_running"]:
        feed_box.markdown(
            '<div class="da-card" style="text-align:center;padding:3.8rem 1.5rem;">'
            '<div style="font-size:2.6rem;margin-bottom:0.5rem;">📹</div>'
            '<div style="font-size:1.1rem;font-weight:700;color:#f1f5f9;">Camera Standby</div>'
            '<div style="font-size:0.88rem;color:#94a3b8;margin-top:0.35rem;">'
            'Click <b>Start Webcam</b> above to begin real-time drowsiness monitoring. '
            'No webcam? Use <b>Video Analysis</b> to test on any recorded video.</div></div>',
            unsafe_allow_html=True,
        )
        status_box.markdown(_status_banner_html(STATE_NORMAL, "Waiting for live stream"), unsafe_allow_html=True)
        risk_box.markdown(_risk_bar_html(0.0), unsafe_allow_html=True)
        return

    cap = cv2.VideoCapture(int(camera_index), cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
    if not cap.isOpened():
        cap = cv2.VideoCapture(int(camera_index))
    if not cap.isOpened():
        st.session_state["live_running"] = False
        st.error(
            f"Unable to open webcam device #{camera_index}. "
            "Check camera permissions, close other apps using the camera, or switch to the **Video Analysis** tab."
        )
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    engine = _build_engine(selected_eye, cfg)
    engine.reset_session()
    start_t = time.monotonic()

    try:
        while st.session_state.get("live_running", False):
            ok, frame = cap.read()
            if not ok or frame is None:
                st.warning("Camera frame read failed. Stopping stream.")
                break

            frame = cv2.flip(frame, 1)
            elapsed = time.monotonic() - start_t
            pred = engine.process_frame(frame, timestamp=elapsed, play_local_audio=audio_enabled, draw_overlay=True)

            feed_box.image(cv2.cvtColor(pred.annotated_bgr, cv2.COLOR_BGR2RGB), channels="RGB", width="stretch")

            reason_txt = pred.snapshot.reasons[0] if pred.snapshot.reasons else ""
            status_box.markdown(_status_banner_html(pred.snapshot.status, reason_txt), unsafe_allow_html=True)
            risk_box.markdown(_risk_bar_html(pred.snapshot.risk_score), unsafe_allow_html=True)

            with metrics_box.container():
                m1, m2 = st.columns(2)
                m1.metric("Eye State", pred.eye_state, f"{pred.eye_confidence*100:.0f}% conf")
                m2.metric("Mouth State", pred.yawn_state, f"{pred.yawn_confidence*100:.0f}% conf")
                m3, m4 = st.columns(2)
                m3.metric("PERCLOS (15s)", f"{pred.snapshot.perclos*100:.1f}%", f"Closed {pred.snapshot.closed_duration:.1f}s")
                m4.metric("Blinks / Yawns", f"{pred.snapshot.blink_count} / {pred.snapshot.yawn_event_count}", f"Backend: {pred.backend}")

            if pred.left_eye_preview is not None or pred.right_eye_preview is not None or pred.mouth_preview is not None:
                with crops_box.container():
                    st.caption("Model Inputs (CLAHE-Aligned)")
                    cc1, cc2, cc3 = st.columns(3)
                    if pred.left_eye_preview is not None:
                        cc1.image(pred.left_eye_preview, caption="Left Eye", width="stretch")
                    if pred.right_eye_preview is not None:
                        cc2.image(pred.right_eye_preview, caption="Right Eye", width="stretch")
                    if pred.mouth_preview is not None:
                        cc3.image(pred.mouth_preview, caption="Mouth", width="stretch")

            if pred.alert.get("triggered") and audio_enabled:
                audio_box.markdown(engine.alerts.get_html_audio_tag(), unsafe_allow_html=True)

            time.sleep(0.02)
    finally:
        cap.release()
        engine.close()


# ---------------------------------------------------------------------------
# C. Video Analysis
# ---------------------------------------------------------------------------
def render_video_analysis() -> None:
    st.markdown("## 🎞️ Uploaded Video Analysis")
    st.caption("Upload a driver recording (MP4, AVI, MOV, MKV) to analyze frame-by-frame drowsiness, yawning events, and risk timeline.")

    eye_options = [k for k in ("mobilenetv2", "custom_cnn", "efficientnetb0") if k in available_models]
    if not eye_options:
        _missing_models_notice()
        return

    uploaded = st.file_uploader("Upload Driver Video", type=["mp4", "avi", "mov", "mkv"])
    c1, c2, c3, c4 = st.columns(4)
    selected_eye = c1.selectbox("Eye Model", eye_options, format_func=lambda k: AVAILABLE_EYE_MODEL_PATHS[k][0])
    frame_stride = c2.slider("Analyze every N frames", 1, 10, 3, 1, help="Higher values analyze faster on CPU.")
    max_seconds = c3.slider("Max duration to scan (s)", 5, 180, 45, 5)
    use_ear_fusion = c4.toggle("EAR/MAR Fusion Guard", value=True, key="vid_ear")

    if uploaded is None:
        st.info("Upload a video file above to begin automated drowsiness analysis.")
        return

    if not st.button("🚀 Analyze Video", type="primary"):
        return

    suffix = Path(uploaded.name).suffix or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded.read())
        tmp_path = tmp.name

    cfg = MonitoringConfig(use_ear_fusion=use_ear_fusion, audio_enabled=False)
    engine = _build_engine(selected_eye, cfg)
    cap = cv2.VideoCapture(tmp_path)

    if not cap.isOpened():
        st.error("OpenCV could not open the uploaded video file. Please try an MP4 (H.264) clip.")
        os.unlink(tmp_path)
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    limit_frames = min(total_frames, int(max_seconds * fps)) if total_frames > 0 else int(max_seconds * fps)

    prog = st.progress(0.0, text="Initializing video analysis...")
    preview = st.empty()
    records: List[dict] = []
    frame_idx = 0
    analyzed = 0
    sample_alert_frame = None

    try:
        while frame_idx < limit_frames:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if frame_idx % frame_stride == 0:
                ts = frame_idx / fps
                pred = engine.process_frame(frame, timestamp=ts, play_local_audio=False, draw_overlay=True)
                records.append({
                    "time_s": round(ts, 2),
                    "status": pred.snapshot.status,
                    "risk_score": pred.snapshot.risk_score,
                    "eye_state": pred.eye_state,
                    "eye_closed_prob": pred.eye_closed_prob,
                    "yawn_state": pred.yawn_state,
                    "yawn_prob": pred.yawn_prob,
                    "perclos": pred.snapshot.perclos,
                    "ear": pred.ear,
                    "mar": pred.mar,
                })
                if analyzed % 8 == 0:
                    preview.image(cv2.cvtColor(pred.annotated_bgr, cv2.COLOR_BGR2RGB), caption=f"Preview @ {ts:.1f}s — {pred.snapshot.status}", width="stretch")
                if sample_alert_frame is None and pred.snapshot.status in (STATE_DROWSY, STATE_WARNING):
                    sample_alert_frame = cv2.cvtColor(pred.annotated_bgr, cv2.COLOR_BGR2RGB)
                analyzed += 1

            frame_idx += 1
            if limit_frames > 0 and frame_idx % 5 == 0:
                prog.progress(min(1.0, frame_idx / limit_frames), text=f"Analyzing frame {frame_idx}/{limit_frames} ({frame_idx/fps:.1f}s)...")
    finally:
        cap.release()
        events = list(engine.temporal.events)
        blink_count = engine.temporal.blink_count
        yawn_events = engine.temporal.yawn_event_count
        drowsy_events = engine.temporal.drowsy_event_count
        engine.close()
        try:
            os.unlink(tmp_path)
        except Exception:
            pass

    prog.progress(1.0, text="Analysis complete!")
    if not records:
        st.warning("No frames could be analyzed from this video.")
        return

    df = pd.DataFrame(records)
    st.markdown('<div class="section-title">Detection Summary</div>', unsafe_allow_html=True)
    s1, s2, s3, s4, s5 = st.columns(5)
    s1.metric("Frames Analyzed", f"{len(df):,}", f"{df['time_s'].max():.1f}s scanned")
    s2.metric("Drowsy Events", f"{drowsy_events}")
    s3.metric("Yawn Events", f"{yawn_events}")
    s4.metric("Natural Blinks", f"{blink_count}")
    s5.metric("Peak Risk Score", f"{df['risk_score'].max():.0f} / 100")

    # Timeline Plotly chart
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["time_s"], y=df["risk_score"], name="Risk Score (0–100)", line=dict(color="#22d3ee", width=2.4), fill="tozeroy", fillcolor="rgba(34,211,238,0.12)"))
    fig.add_trace(go.Scatter(x=df["time_s"], y=df["eye_closed_prob"] * 100.0, name="P(Closed Eye) %", line=dict(color="#3b82f6", width=1.6, dash="dot")))
    fig.add_trace(go.Scatter(x=df["time_s"], y=df["yawn_prob"] * 100.0, name="P(Yawn) %", line=dict(color="#f59e0b", width=1.6, dash="dash")))
    fig.update_layout(
        title="Driver Fatigue Risk & Model Probabilities Over Time",
        xaxis_title="Video Timestamp (seconds)",
        yaxis_title="Score / Probability (%)",
        yaxis_range=[0, 105],
        template="plotly_dark",
        paper_bgcolor="#0b1324",
        plot_bgcolor="#101b33",
        height=380,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    st.plotly_chart(fig, width="stretch")

    c_ev, c_img = st.columns([1.2, 1.0])
    with c_ev:
        st.markdown("#### Detected Fatigue Events")
        if events:
            st.dataframe(pd.DataFrame(events), width="stretch", hide_index=True)
        else:
            st.success("No sustained WARNING, YAWN, or DROWSY events were detected in the scanned clip.")
        csv_bytes = df.to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Download Frame-by-Frame CSV", csv_bytes, file_name="driveaware_video_analysis.csv", mime="text/csv")
    with c_img:
        if sample_alert_frame is not None:
            st.markdown("#### First Flagged Frame")
            st.image(sample_alert_frame, width="stretch")


# ---------------------------------------------------------------------------
# D. Model Performance
# ---------------------------------------------------------------------------
def render_model_performance() -> None:
    st.markdown("## 📊 Model Performance & Comparison")
    st.caption("All metrics, confusion matrices, learning curves, and Grad-CAM heatmaps below come strictly from real training and held-out evaluation runs.")

    results = load_evaluation_results()
    if not results:
        _missing_models_notice()
        return

    # KPI table comparing all trained models
    rows = []
    for key in ("custom_cnn_eye", "mobilenetv2_eye", "efficientnetb0_eye", "yawn_cnn"):
        if key not in results:
            continue
        r = results[key]
        rows.append({
            "Model": r.get("display_name", key),
            "Evaluation Split": r.get("split", "test"),
            "Samples": f"{r.get('num_samples', 0):,}",
            "Accuracy": f"{r.get('accuracy', 0)*100:.2f}%",
            "Precision": f"{r.get('precision', 0)*100:.2f}%",
            "Recall": f"{r.get('recall', 0)*100:.2f}%",
            "F1-Score": f"{r.get('f1_score', 0)*100:.2f}%",
            "ROC-AUC": f"{r.get('roc_auc', 0)*100:.2f}%",
            "Params": f"{r.get('parameters', 0):,}",
            "Train Time": f"{r.get('training_seconds', 0):.0f}s",
        })

    st.markdown('<div class="section-title">Summary Metrics (Held-Out Test Sets)</div>', unsafe_allow_html=True)
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    # Side-by-side comparison chart & ROC curve
    comp_col, roc_col = st.columns([1.2, 1.0])
    comp_path = PLOTS_DIR / "model_comparison.png"
    with comp_col:
        if comp_path.exists():
            st.image(str(comp_path), caption="Custom CNN vs. Transfer Learning (Real Subject-Disjoint Test Set)", width="stretch")
    with roc_col:
        fig_roc = go.Figure()
        palette = {"custom_cnn_eye": "#22d3ee", "mobilenetv2_eye": "#3b82f6", "efficientnetb0_eye": "#10b981", "yawn_cnn": "#f59e0b"}
        for key, color in palette.items():
            rc = results.get(key, {}).get("roc_curve", {})
            if rc.get("fpr") and rc.get("tpr"):
                auc_val = results[key].get("roc_auc", 0)
                fig_roc.add_trace(go.Scatter(x=rc["fpr"], y=rc["tpr"], name=f"{results[key]['display_name']} (AUC={auc_val:.3f})", line=dict(color=color, width=2.2)))
        fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name="Random Chance", line=dict(color="#64748b", width=1.2, dash="dash")))
        fig_roc.update_layout(
            title="ROC Curves (Held-Out Test Data)",
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            template="plotly_dark",
            paper_bgcolor="#0b1324",
            plot_bgcolor="#101b33",
            height=340,
        )
        st.plotly_chart(fig_roc, width="stretch")

    # Cross-domain RGB eye robustness note if evaluated
    cross_items = [(results[k]["display_name"], results[k]["cross_domain_rgb"]) for k in ("custom_cnn_eye", "mobilenetv2_eye") if k in results and "cross_domain_rgb" in results[k]]
    if cross_items:
        st.markdown('<div class="section-title">IR-to-RGB Cross-Domain Generalization Check</div>', unsafe_allow_html=True)
        ccols = st.columns(len(cross_items))
        for col, (name, cr) in zip(ccols, cross_items):
            col.markdown(
                _metric_card(
                    f"{name} on RGB Eyes",
                    f"{cr['accuracy']*100:.2f}%",
                    f"F1: {cr['f1_score']*100:.2f}% on {cr['num_samples']:,} unseen RGB eyes (Yawn-Eye dataset)",
                ),
                unsafe_allow_html=True,
            )

    # Per-model tabs
    available_keys = [k for k in ("custom_cnn_eye", "mobilenetv2_eye", "efficientnetb0_eye", "yawn_cnn") if k in results]
    tabs = st.tabs([results[k]["display_name"] for k in available_keys])
    for tab, key in zip(tabs, available_keys):
        r = results[key]
        with tab:
            tc1, tc2 = st.columns([1.0, 1.35])
            cm_p = _resolve_asset(r.get("confusion_matrix_plot"))
            hist_p = _resolve_asset(r.get("history_plot"))
            if cm_p:
                tc1.image(str(cm_p), caption="Confusion Matrix", width="stretch")
            if hist_p:
                tc2.image(str(hist_p), caption="Training & Validation Curves", width="stretch")

            gcam_p = _resolve_asset(r.get("gradcam_plot"))
            if gcam_p:
                st.markdown("#### Grad-CAM Explainability (Model Attention Regions)")
                st.image(str(gcam_p), caption="Regions highlighted in warm colors most strongly influence the CNN's prediction.", width="stretch")


# ---------------------------------------------------------------------------
# E. Dataset Overview
# ---------------------------------------------------------------------------
def render_dataset_overview() -> None:
    st.markdown("## 🗂️ Dataset Overview")
    st.caption("Real file counts, class distributions, sample previews, and data-leakage audit for both datasets.")

    if st.button("🔄 Rescan Local Datasets & Refresh Plots"):
        with st.spinner("Scanning dataset directories..."):
            generate_dataset_summary_and_plots()
        st.success("Dataset summary refreshed!")
        st.rerun()

    summary = load_dataset_summary()
    if not summary:
        st.info("No dataset summary cached yet. Click **Rescan Local Datasets & Refresh Plots** above.")
        return

    mrl = summary.get("mrl_eye", {})
    yawn = summary.get("yawn_eye", {})

    tab1, tab2 = st.tabs(["MRL Eye Dataset (Main Eye Classifier)", "Yawn Eye Dataset (Yawn + Cross-Domain RGB)"])

    with tab1:
        if not mrl.get("exists"):
            st.warning("MRL Eye Dataset not found under `datasets/mrl_eye/`.")
        else:
            cc = mrl.get("class_counts", {})
            k1, k2, k3, k4 = st.columns(4)
            k1.markdown(_metric_card("Total Eye Images", f"{mrl.get('total_images', 0):,}", "Near-infrared eye crops"), unsafe_allow_html=True)
            k2.markdown(_metric_card("Open (Awake)", f"{cc.get('Open', 0):,}", f"{cc.get('Open',0)/max(1,mrl.get('total_images',1))*100:.1f}%"), unsafe_allow_html=True)
            k3.markdown(_metric_card("Closed (Sleepy)", f"{cc.get('Closed', 0):,}", f"{cc.get('Closed',0)/max(1,mrl.get('total_images',1))*100:.1f}%"), unsafe_allow_html=True)
            k4.markdown(_metric_card("Unique Subjects", f"{mrl.get('unique_subjects', 0)}", "Subject IDs parsed from filenames"), unsafe_allow_html=True)

            overlap = mrl.get("presplit_subject_overlap_train_test", 0)
            if overlap > 0:
                st.warning(
                    f"**Data Leakage Audit:** The original Kaggle pre-split puts **{overlap} overlapping subjects** "
                    "in both `train/` and `test/`. DriveAware AI overrides this using **subject-disjoint "
                    "`GroupShuffleSplit`** so test evaluation measures true generalization to unseen drivers."
                )

            p_dist = PLOTS_DIR / "mrl_class_distribution.png"
            if p_dist.exists():
                st.image(str(p_dist), width="stretch")
            p_samp = PLOTS_DIR / "mrl_samples.png"
            if p_samp.exists():
                st.image(str(p_samp), width="stretch")

    with tab2:
        if not yawn.get("exists"):
            st.warning("Yawn Eye Dataset not found under `datasets/yawn_eye/`.")
        else:
            cc = yawn.get("class_counts", {})
            y1, y2, y3, y4 = st.columns(4)
            y1.markdown(_metric_card("Total Images", f"{yawn.get('total_images', 0):,}", "RGB facial & eye crops"), unsafe_allow_html=True)
            y2.markdown(_metric_card("Yawn", f"{cc.get('yawn', 0):,}", "Training target: 1"), unsafe_allow_html=True)
            y3.markdown(_metric_card("No Yawn", f"{cc.get('no_yawn', 0):,}", "Training target: 0"), unsafe_allow_html=True)
            y4.markdown(_metric_card("RGB Open / Closed", f"{cc.get('Open', 0):,} / {cc.get('Closed', 0):,}", "Used for cross-domain eval"), unsafe_allow_html=True)

            p_ydist = PLOTS_DIR / "yawn_class_distribution.png"
            if p_ydist.exists():
                st.image(str(p_ydist), width="stretch")
            p_ysamp = PLOTS_DIR / "yawn_samples.png"
            if p_ysamp.exists():
                st.image(str(p_ysamp), width="stretch")


# ---------------------------------------------------------------------------
# F. About Project
# ---------------------------------------------------------------------------
def render_about() -> None:
    st.markdown("## ℹ️ About DriveAware AI")

    st.markdown(
        """
        <div class="da-card" style="margin-bottom:1rem;">
          <div class="feature-title">Project Overview</div>
          <p class="feature-text" style="font-size:0.93rem;">
            <b>DriveAware AI</b> is a university Deep Learning &amp; Computer Vision project designed to
            detect driver fatigue early using Convolutional Neural Networks (CNNs). It integrates real-time
            facial landmark localization, dual CNN models (from-scratch Custom CNN and ImageNet-pretrained
            MobileNetV2), a dedicated yawning classifier, temporal blink-filtering logic, Grad-CAM explainability,
            and an automotive-inspired monitoring interface.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_tech, col_arch = st.columns(2)
    with col_tech:
        st.markdown('<div class="section-title">Technologies Used</div>', unsafe_allow_html=True)
        tech_items = [
            ("Deep Learning", "TensorFlow / Keras · CNN · MobileNetV2 Transfer Learning"),
            ("Computer Vision", "OpenCV · MediaPipe FaceLandmarker · CLAHE Alignment"),
            ("Data & Metrics", "NumPy · Pandas · Scikit-learn · GroupShuffleSplit"),
            ("Visualization", "Matplotlib · Seaborn · Plotly · Grad-CAM"),
            ("Dashboard GUI", "Streamlit with custom Dark Navy automotive styling"),
            ("Alert Engine", "Time-based state machine + non-blocking audio chime"),
        ]
        for k, v in tech_items:
            st.markdown(f"- **{k}:** {v}")

    with col_arch:
        st.markdown('<div class="section-title">Real-Time Pipeline</div>', unsafe_allow_html=True)
        st.markdown(
            """
            1. **Frame Capture** (Webcam or uploaded video via OpenCV)
            2. **Face & Landmark Localization** (MediaPipe FaceLandmarker, Haar fallback)
            3. **ROI Extraction** (Padded square eye crops + mouth region + EAR/MAR)
            4. **Domain Alignment** (Grayscale + CLAHE equalization for IR → RGB eyes)
            5. **CNN Inference** (Eye-state CNN + Yawning CNN predictions)
            6. **Temporal Analysis** (Time-based blink filtering → NORMAL / WARNING / DROWSY)
            7. **Alert Dispatch** (Cooldown-controlled visual banner + toggleable audio chime)
            """
        )

    st.markdown('<div class="section-title">Project Team (Editable Placeholders)</div>', unsafe_allow_html=True)
    cols = st.columns(len(st.session_state["team_members"]))
    for col, m in zip(cols, st.session_state["team_members"]):
        col.markdown(
            f'<div class="team-card">'
            f'<div class="team-role">{m["role"]}</div>'
            f'<div class="team-name">{m["name"]}</div>'
            f'<div class="team-id">{m["id"]}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    with st.expander("✏️ Edit Team Members"):
        updated = []
        for idx, m in enumerate(st.session_state["team_members"]):
            e1, e2, e3 = st.columns(3)
            name = e1.text_input(f"Name #{idx+1}", value=m["name"], key=f"tm_n_{idx}")
            role = e2.text_input(f"Role #{idx+1}", value=m["role"], key=f"tm_r_{idx}")
            sid = e3.text_input(f"Student ID #{idx+1}", value=m["id"], key=f"tm_i_{idx}")
            updated.append({"name": name, "role": role, "id": sid})
        if st.button("Save Team Info"):
            st.session_state["team_members"] = updated
            st.rerun()


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------
if page == NAV_ITEMS[0]:
    render_home()
elif page == NAV_ITEMS[1]:
    render_live_monitoring()
elif page == NAV_ITEMS[2]:
    render_video_analysis()
elif page == NAV_ITEMS[3]:
    render_model_performance()
elif page == NAV_ITEMS[4]:
    render_dataset_overview()
elif page == NAV_ITEMS[5]:
    render_about()
