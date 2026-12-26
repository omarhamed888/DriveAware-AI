"""DriveAware AI • local Streamlit demonstration. Run python -m streamlit run app.py."""
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import json
import time
from contextlib import closing
from html import escape

import cv2
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.alert_system import play_browser_chime
from src.config import (
    ALERT_WAV_PATH, DATASET_SUMMARY_PATH, EVALUATION_RESULTS_PATH, FACE_LANDMARKER_MODEL_PATH,
    MRL_DATASET_DIR, PLOTS_DIR, STYLES_CSS_PATH, TRAINING_HISTORY_DIR, YAWN_CNN_PATH,
    YAWN_DATASET_DIR, MonitoringConfig,
)
from src.drowsiness_detection import AVAILABLE_EYE_MODEL_PATHS, DrowsinessDetectorEngine, get_available_models
from src.temporal_analysis import STATE_UNKNOWN
from src.video_analysis import DEMO_STILLS, analyze, demo_frames, uploaded_frames

st.set_page_config(page_title="DriveAware AI", page_icon=":material/visibility:", layout="wide")
st.html(STYLES_CSS_PATH)
models = get_available_models()
eyes = [key for key in AVAILABLE_EYE_MODEL_PATHS if key in models]
names = {"mobilenetv2": "MobileNetV2", "custom_cnn": "Custom CNN",
         "efficientnetb0": "EfficientNetB0", "yawn_cnn": "Yawn CNN"}
colors = ["#2259df", "#0b9486", "#8051cd", "#be600d"]
components = [(name, key in models) for key, name in names.items()
              if key != "efficientnetb0" or key in models]
components.append(("MediaPipe", FACE_LANDMARKER_MODEL_PATH.is_file()))


def read_json(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (ValueError, OSError):
        return {}


results = read_json(EVALUATION_RESULTS_PATH)
summary = read_json(DATASET_SUMMARY_PATH)
keys = [k for k in ("mobilenetv2_eye", "custom_cnn_eye", "efficientnetb0_eye", "yawn_cnn")
        if k in results and isinstance(results[k], dict) and "accuracy" in results[k]]


def symbol(name):
    return f'<span aria-hidden="true" class="symbol">{name}</span>'


def stats(items):
    cells = "".join(
        f'<div class="reading"><span class="tile">{symbol(icon)}</span>'
        f'<div><span>{label}</span><strong>{value}</strong><small>{detail}</small></div></div>'
        for icon, label, value, detail in items
    )
    st.html(f'<div class="readings">{cells}</div>')


def chart(fig, height=260, legend=True):
    fig.update_layout(
        template="plotly_white", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        height=height, margin=dict(l=5, r=15, t=15, b=5),
        font=dict(family="Manrope, sans-serif", size=14, color="#52627c"),
        hovermode="x unified", showlegend=legend,
        legend=dict(orientation="h", x=0, y=-0.22, yanchor="top"),
    )
    fig.update_xaxes(showgrid=False, zeroline=False, automargin=True)
    fig.update_yaxes(gridcolor="#e6ebf3", zeroline=False, automargin=True, gridwidth=1)
    st.plotly_chart(fig, theme=None, config={"displayModeBar": False, "scrollZoom": False})


def training_chart():
    options = [k for k in keys if (TRAINING_HISTORY_DIR / f"history_{k}.json").exists()]
    with st.container(horizontal=True, vertical_alignment="center", key="plothead"):
        st.html("<h2>Training accuracy</h2>")
        if options:
            selected = st.selectbox("Training history", options, format_func=lambda k: results[k]["display_name"],
                                    label_visibility="collapsed", width=168)
    if not options:
        st.info("Train a model to record accuracy by epoch.")
        return
    history = read_json(TRAINING_HISTORY_DIR / f"history_{selected}.json").get("history", {})
    if not history.get("accuracy"):
        st.warning("The training history could not be read.")
        return
    fig = go.Figure()
    for key, label, color in zip(["accuracy", "val_accuracy"], ["Training", "Validation"], colors):
        values = history.get(key, [])
        fig.add_scatter(x=list(range(1, len(values) + 1)), y=values, name=label, mode="lines+markers",
                        line=dict(width=2.6, color=color, dash="dash" if key == "val_accuracy" else "solid"),
                        marker=dict(size=7, symbol="diamond" if key == "val_accuracy" else "circle"),
                        hovertemplate="%{y:.2%}<extra></extra>")
    fig.update_yaxes(tickformat=".0%", rangemode="normal", range=[max(0, min(
        history["accuracy"] + history.get("val_accuracy", [])) - 0.04), 1.01])
    fig.update_xaxes(dtick=1 if len(history["accuracy"]) <= 12 else 2, hoverformat="d",
                     title_text="Epoch", title_standoff=6)
    chart(fig, height=255)


def dashboard():
    with st.container(key="drive"):
        st.html('<div class="intro"><h2>Driver drowsiness<br>detection</h2>'
                '<p>Track eye closure and yawning in real time or check a recorded drive for signs of fatigue.</p></div>')
        with st.container(horizontal=True, key="actions"):
            st.page_link(pages["live"], label="Live monitoring", icon=":material/videocam:")
            st.page_link(pages["video"], label="Analyze video", icon=":material/upload_file:")
    best = max((k for k in keys if k.endswith("_eye")), key=lambda k: results[k]["accuracy"], default=None)
    total = sum(summary.get(k, {}).get("total_images", 0) for k in ("mrl_eye", "yawn_eye"))
    yawn = results.get("yawn_cnn", {})
    stats([
        ("visibility", "Eye accuracy", f'{results[best]["accuracy"]:.2%}' if best else "—",
         f'{escape(results[best]["display_name"])} · MRL test' if best else "No results"),
        ("face", "Yawn accuracy", f'{yawn["accuracy"]:.2%}' if "accuracy" in yawn else "—",
         "Yawn CNN · Yawn-Eye test"),
        ("database", "Dataset images", f"{total:,}" if total else "—", "MRL Eye + Yawn-Eye"),
    ])
    left, right = st.columns([1.7, 1], gap="medium")
    with left.container(key="curves", border=True):
        training_chart()
    with right.container(key="systems", border=True):
        st.html("<h2>Model status</h2>")
        rows = ""
        for name, found in components:
            status = "Available" if found else "Missing"
            rows += (f'<div class="file">{symbol("center_focus_strong" if name == "MediaPipe" else "memory")}'
                     f'{name}<span class="health {"ok" if found else "missing"}">{status}</span></div>')
        st.html(f'<div class="files">{rows}</div>')
        st.page_link(pages["models"], label="View performance", icon=":material/arrow_forward:", icon_position="right")
    st.caption("Test accuracy measures image classification. Live results depend on lighting, pose and camera quality.")


@st.cache_resource(show_spinner=False)
def load_predictor(path, modified):
    """Cache by file version. Trace once instead of running Keras eagerly per frame."""
    import tensorflow as tf
    model = tf.keras.models.load_model(path, compile=False)

    @tf.function(input_signature=[tf.TensorSpec([None, *model.input_shape[1:]], tf.float32)])
    def predict(batch):
        return model(batch, training=False)

    predict(tf.zeros([1, *model.input_shape[1:]]))
    return lambda batch, training=False: predict(batch)


def build_engine(key, cfg):
    def load(path):
        return load_predictor(str(path), path.stat().st_mtime_ns)

    return DrowsinessDetectorEngine(key, cfg, use_yawn_model="yawn_cnn" in models,
                                    eye_model=load(models[key]),
                                    yawn_model=load(YAWN_CNN_PATH) if "yawn_cnn" in models else None)


def check_models():
    if not eyes:
        st.error("No eye classifier found. Restore a trained eye model under models/ or train one.")
        st.code("python -m src.train --model mobilenetv2")
        st.stop()
    if "yawn_cnn" not in models:
        st.warning("Yawn CNN missing. Only eye closure will be analyzed.")
    if not FACE_LANDMARKER_MODEL_PATH.exists():
        st.warning("Face landmarks are unavailable. OpenCV can estimate regions without EAR or MAR.")


def show_error(error):
    st.error(f"Analysis stopped. {error}" if isinstance(error, ValueError) else
             "Analysis stopped. Check the model files and input, then try again.")
    with st.expander("Technical details"):
        st.code(str(error))


def readings(pred):
    snap = pred.snapshot
    known = snap.status != STATE_UNKNOWN
    risk = f"{snap.risk_score:.0f} / 100" if known else "—"
    fraction = f"{snap.perclos:.1%}" if known else "—"
    duration = f"{snap.closed_duration:.1f} s" if known else "—"
    pairs = [("Risk score", risk), ("Eyes", pred.eye_state), ("Yawn", pred.yawn_state),
             ("Closed time", duration), ("PERCLOS · 15 s", fraction),
             ("Blinks / yawns", f"{snap.blink_count} / {snap.yawn_event_count}")]
    rows = "".join(f'<div class="pair"><span>{k}</span><b>{v}</b></div>' for k, v in pairs)
    return (f'<div class="signal {snap.status}" role="status"><strong>{snap.status.title()}</strong>'
            f'<div>{escape(snap.reasons[0])}</div></div>{rows}')


def live():
    check_models()
    st.write("Use the camera on the computer running DriveAware. Keep one face centered in the frame.")
    with st.expander("Camera and alert settings", icon=":material/tune:"):
        a, b, c = st.columns(3)
        model = a.selectbox("Eye classifier", eyes, format_func=names.get)
        camera = b.number_input("Camera index", 0, 5, 0)
        has_chime = ALERT_WAV_PATH.is_file()
        audio = c.toggle("Audio alerts", has_chime, disabled=not has_chime)
        fusion = c.toggle("EAR / MAR guard", True, help="Use landmark geometry alongside CNN predictions.")
        eye = a.slider("Eye closure threshold", 0.30, 0.85, 0.50, 0.05)
        yawn = b.slider("Yawn threshold", 0.35, 0.85, 0.55, 0.05)
        warn = a.slider("Warning after (s)", 0.5, 2.5, 0.9, 0.1)
        danger = b.slider("Drowsy after (s)", 1.0, 4.0, 1.8, 0.1)
        cooldown = c.slider("Alert cooldown (s)", 2.0, 15.0, 5.0, 0.5)
        st.caption("Changing settings stops the current session. Start a new session to apply them.")
    if danger <= warn:
        st.warning("Set the drowsy time above the warning time.")
    with st.container(horizontal=True):
        control = st.empty()
        start = control.button("Start camera", icon=":material/videocam:", type="primary", disabled=danger <= warn)
        if st.session_state.pop("retry_camera", False) and danger > warn:
            start = True
        if start:
            control.button("Stop camera", icon=":material/stop_circle:", type="primary")
        if st.button("Test sound", icon=":material/volume_up:", disabled=start or not audio):
            play_browser_chime(st.empty())
    feed, panel = st.columns([1.6, 1])
    screen, dashboard_box, inputs, sound = feed.empty(), panel.empty(), panel.empty(), st.empty()
    if not start:
        screen.html(f'<div class="standby">{symbol("videocam_off")}<strong>Camera off</strong>'
                    '<span>Start the camera to see live predictions.</span></div>')
        with dashboard_box.container():
            st.html("<h2>Ready to monitor</h2>")
            st.write(f"Using **{names[model]}**. A continuous eye closure triggers a warning at "
                        f"{warn:.1f} s and a drowsy alert at {danger:.1f} s.")
            st.page_link(pages["video"], label="Try a sample without a camera", icon=":material/arrow_forward:",
                            icon_position="right")
        return
    cfg = MonitoringConfig(eye_closed_threshold=eye, yawn_threshold=yawn, use_ear_fusion=fusion,
                           eye_warning_seconds=warn, eye_drowsy_seconds=danger,
                           alert_cooldown_seconds=cooldown, audio_enabled=audio)
    cap = None
    try:
        with st.spinner("Opening camera…"):
            cap = cv2.VideoCapture(int(camera), cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
            if not cap.isOpened() and os.name == "nt":
                cap.release()
                cap = cv2.VideoCapture(int(camera))
        if not cap.isOpened():
            control.button("Retry camera", icon=":material/replay:", on_click=retry_camera)
            st.error("Camera unavailable. Check permissions, close other camera apps or try another camera index.")
            st.page_link(pages["video"], label="Open video analysis", icon=":material/movie:")
            return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        with st.spinner("Loading classifiers…"):
            engine = build_engine(model, cfg)
        with closing(engine):
            start_time = time.monotonic()
            # Any widget rerun (including Stop) exits this script and releases both resources.
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    st.warning("Camera disconnected. Reconnect it and select Retry camera.")
                    break
                pred = engine.process_frame(cv2.flip(frame, 1), timestamp=time.monotonic() - start_time)
                screen.image(pred.annotated_bgr, channels="BGR", width="stretch")
                dashboard_box.html(readings(pred))
                with inputs.container():
                    if pred.face_detected:
                        st.caption(f"Model inputs · {pred.backend.replace('_', ' ')}")
                        for col, image, label in zip(st.columns(3), [pred.left_eye_preview, pred.right_eye_preview,
                                                                    pred.mouth_preview], ["Left eye", "Right eye", "Face"]):
                            if image is not None:
                                col.image(image, caption=label, width=80)
                if pred.alert["triggered"] and audio:
                    audio = play_browser_chime(sound, pred.alert["alert_count"])
                time.sleep(0.02)
    except Exception as exc:
        show_error(exc)
    finally:
        if cap is not None:
            cap.release()
    control.button("Retry camera", icon=":material/replay:", on_click=retry_camera)


def retry_camera():
    st.session_state.retry_camera = True


def video_report(report, label):
    df = report.frames
    known = df.status.ne(STATE_UNKNOWN)
    st.subheader("Analysis report", anchor=False)
    st.caption(f"{label} · {report.backend.replace('_', ' ')} · {len(df)} samples · "
               f"{df.time_s.iloc[-1]:.2f} s last sample · {known.mean():.0%} trackable")
    csv = df.assign(source=label, backend=report.backend).to_csv(index=False).encode()
    st.download_button("Download CSV", csv, "driveaware.csv", "text/csv",
                       icon=":material/download:", on_click="ignore")
    if not known.any():
        st.warning("No usable face and eye readings. Try a brighter, front-facing recording of one person.")
        st.image(report.last_frame, channels="BGR", width=550)
        return
    if not known.all():
        st.warning("Tracking was lost in part of this clip. Gaps appear as UNKNOWN in the export.")
    stats([("warning", "Drowsy events", report.drowsy, "Entries into Drowsy"),
           ("face", "Yawns", report.yawns, f"{report.blinks} brief blinks"),
           ("speed", "Peak risk", f"{df.risk_score.max():.0f} / 100", "Rule-based score")])
    with st.container(border=True):
        st.subheader("Fatigue timeline", anchor=False)
        fig = go.Figure()
        for field, label, color in zip(["risk_score", "eye_closed_prob", "yawn_prob"],
                                       ["Risk score", "Eye closure %", "Yawn %"], colors):
            if df[field].notna().any():
                fig.add_scatter(x=df.time_s, y=df[field] * (1 if field == "risk_score" else 100),
                                name=label, mode="lines+markers" if len(df) < 60 else "lines",
                                line=dict(color=color, width=2), hovertemplate="%{y:.1f}<extra></extra>")
        fig.update_xaxes(title_text="Seconds")
        fig.update_yaxes(range=[-2, 103])
        chart(fig, 345)
        st.caption("Alerts use duration and PERCLOS directly. Risk is a separate weighted score. "
                   "The other curves show raw CNN probabilities. "
                   "The EAR / MAR guard can change the final classification.")
    events, frame = st.columns([1.25, 1])
    events.subheader("Events", anchor=False)
    if report.events:
        events.dataframe(pd.DataFrame(report.events), hide_index=True, width="stretch")
    else:
        events.write("No sustained events in the tracked frames.")
    frame.image(report.flagged if report.flagged is not None else report.last_frame, channels="BGR",
                caption="First flagged frame" if report.flagged is not None else "Last sampled frame",
                width="stretch")


def video():
    check_models()
    mode = st.segmented_control("Video source", ["Upload video", "Sample demo"], default="Upload video",
                                selection_mode="single", required=True, label_visibility="collapsed")
    demo = mode == "Sample demo"
    upload = None
    if demo:
        st.info("Two local Yawn-Eye test images repeat over five seconds to demonstrate the timing rules. "
                "This is a staged sequence of stills. The classifiers run on each sample.")
        if not all(p.exists() for p in DEMO_STILLS):
            st.warning("Sample images missing. Restore the Yawn-Eye dataset or upload a recording.")
            return
    else:
        upload = st.file_uploader("Choose a driver recording", type=["mp4", "avi", "mov", "mkv"])
        st.caption("Choose a clip with one visible face, or select Sample demo to try the detector without a file.")
    with st.container(border=True):
        a, b = st.columns(2)
        model = a.selectbox("Eye classifier", eyes, format_func=names.get)
        fusion = b.toggle("EAR / MAR guard", True, help="Use eye and mouth geometry alongside CNN predictions.")
        stride, seconds = 1, 5
        if not demo:
            stride = a.slider("Sample every N frames", 1, 10, 3, help="Choose 1 for short blinks.")
            seconds = b.slider("Scan up to (seconds)", 5, 180, 45, 5)
        run = st.button("Run sample" if demo else "Analyze video", type="primary", icon=":material/play_arrow:",
                        disabled=not demo and upload is None)
    signature = ("demo" if demo else getattr(upload, "file_id", None), model, fusion, stride, seconds)
    if run:
        st.session_state.pop("report", None)
        progress, preview = st.empty(), st.empty()

        def update(fraction, ts, image):
            progress.progress(fraction, text=f"Analyzing · {ts:.1f} s")
            preview.image(image, channels="BGR", width=520)

        try:
            cfg = MonitoringConfig(use_ear_fusion=fusion, audio_enabled=False)
            with st.spinner("Loading classifiers…"):
                engine = build_engine(model, cfg)
            with closing(engine):
                source = demo_frames() if demo else uploaded_frames(upload, stride, seconds)
                report = analyze(engine, source, update)
            st.session_state.report = signature, report
        except Exception as exc:
            show_error(exc)
        finally:
            progress.empty()
            preview.empty()
    if "report" in st.session_state:
        saved, report = st.session_state.report
        if signature == saved:
            video_report(report, f"{'Sample stills' if demo else 'Uploaded video'} · {names[model]}")
        elif saved[0] != signature[0]:
            st.session_state.pop("report")
        else:
            st.info("Settings changed. Run the analysis again to update the report.")


def plot_file(filename, caption):
    path = PLOTS_DIR / filename
    if path.is_file():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.caption(f"{caption} unavailable. Regenerate the plot during training.")


def performance():
    if not keys:
        st.info("No saved test results. Train a model to generate models/evaluation_results.json.")
        return
    st.write("Held-out image tests at a 0.50 threshold. Precision, recall and F1 use Open for eyes and Yawn for faces.")
    table = []
    for key in keys:
        r = results[key]
        row = {"Classifier": r["display_name"], "Accuracy": f'{r["accuracy"]:.2%}',
               "Test set": r["split"], "Images": r["num_samples"]}
        for field, name in zip(["precision", "recall", "f1_score", "roc_auc"],
                               ["Precision", "Recall", "F1", "ROC AUC"]):
            row[name] = f"{r[field]:.2%}"
        table.append(row)
    st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch")
    with st.container(border=True):
        st.subheader("Infrared vs. color images", anchor=False)
        st.write("The same eye classifiers performed differently on MRL infrared crops and Yawn-Eye RGB crops. "
                 "Neither test measures end-to-end fatigue detection in traffic.")
        comparisons = []
        for key in keys:
            r = results[key]
            rgb = r.get("cross_domain_rgb")
            if rgb:
                comparisons.append({"Model": r["display_name"], "MRL accuracy": f'{r["accuracy"]:.2%}',
                                    "RGB accuracy": f'{rgb["accuracy"]:.2%}', "RGB images": rgb["num_samples"],
                                    "RGB F1": f'{rgb["f1_score"]:.2%}'})
        if comparisons:
            st.dataframe(pd.DataFrame(comparisons), hide_index=True, width="stretch")
        else:
            st.caption("No RGB evaluation available.")
    details, curves = st.tabs(["Model details", "ROC & comparison"])
    with details:
        selected = st.selectbox("Inspect a model", keys, format_func=lambda k: results[k]["display_name"])
        r = results[selected]
        st.write(f'**{r["parameters"]:,} parameters** · {r["train_samples_used"]:,} training images · '
                 f'{r["training_seconds"]:.0f} seconds of training')
        a, b = st.columns([1, 1.25])
        with a:
            plot_file(f"cm_{selected}.png", "Confusion matrix")
        with b:
            plot_file(f"history_{selected}.png", "Training and validation")
        st.subheader("Grad-CAM", anchor=False)
        plot_file(f"gradcam_{selected}.png", "Warm colors highlight regions that influenced the model output.")
    with curves:
        fig = go.Figure()
        for key, color in zip(keys, colors):
            r = results[key]
            roc = r.get("roc_curve", {})
            if roc.get("fpr"):
                fig.add_scatter(x=roc["fpr"], y=roc["tpr"], mode="lines", line=dict(color=color),
                                name=r["display_name"])
        fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Chance", line=dict(color="#566681", dash="dot"))
        fig.update_xaxes(title_text="False positive rate")
        fig.update_yaxes(title_text="True positive rate")
        chart(fig, 430)
        plot_file("model_comparison.png", "Eye classifiers on the MRL test set")


def datasets():
    st.write("Cached dataset inventory. Rescan after changing local images.")
    if st.button("Rescan datasets", icon=":material/refresh:"):
        try:
            with st.spinner("Counting images and preparing plots…"):
                from src.dataset_loader import generate_dataset_summary_and_plots, scan_mrl_dataset, scan_yawn_dataset
                mrl, rgb = scan_mrl_dataset(), scan_yawn_dataset()
                if not mrl["exists"] or not rgb["exists"]:
                    st.warning("Restore both datasets before rescanning. Saved counts were kept.")
                else:
                    generate_dataset_summary_and_plots(mrl, rgb)
                    st.rerun()
        except Exception as exc:
            show_error(exc)
    for tab, key, directory, prefix in zip(st.tabs(["MRL Eye", "Yawn-Eye"]), ["mrl_eye", "yawn_eye"],
                                           [MRL_DATASET_DIR, YAWN_DATASET_DIR], ["mrl", "yawn"]):
        with tab:
            info = summary.get(key, {})
            if not directory.exists():
                st.warning(f"Local files missing from datasets/{directory.name}. Saved data only.")
            if not info.get("exists"):
                st.info("No saved inventory for this dataset.")
                continue
            cc = info["class_counts"]
            st.subheader(f'{info["total_images"]:,} images', anchor=False)
            if prefix == "mrl":
                st.write(f'{info["unique_subjects"]} subjects · {cc["Open"]:,} open · {cc["Closed"]:,} closed')
                st.info(f'The original train and test folders shared {info["presplit_subject_overlap_train_test"]} '
                        'people. GroupShuffleSplit separates subjects before training the MRL classifiers.')
            else:
                st.write(f'{cc["yawn"]:,} yawns · {cc["no_yawn"]:,} non-yawns · '
                         f'{cc["Open"]:,} open eyes · {cc["Closed"]:,} closed eyes')
                st.write("The yawn classifier uses the provided test folder. The RGB eye crops evaluate transfer "
                         "from infrared images. Subject separation is unverified here.")
            plot_file(f"{prefix}_samples.png", "Dataset examples")
            with st.expander("Class distribution and original splits"):
                st.dataframe(pd.DataFrame(info["raw_split_counts"]).T, width="stretch")
                plot_file(f"{prefix}_class_distribution.png", "Class distribution")


def about():
    st.subheader("How DriveAware works", anchor=False)
    st.write("This university computer vision project combines frame-level CNN predictions with timing rules. "
             "It is a demonstration for controlled settings and has no validation for use on the road.")
    st.markdown("""
1. **Capture** a webcam frame or a timestamped sample from a video with OpenCV.
2. **Locate** one face with MediaPipe. OpenCV Haar cascades provide fallback regions.
3. **Prepare** two grayscale eye crops with CLAHE at 96 × 96 and a padded RGB face at 128 × 128.
4. **Classify** eye state with a custom CNN or transfer learning. A separate MobileNetV2 detects yawns.
5. **Check geometry** using eye and mouth aspect ratios (EAR and MAR) when landmarks are available.
6. **Measure time** with continuous closure, sustained yawning and the share of observed time with closed eyes (PERCLOS).
7. **Alert** on a drowsy state. The optional audio has a cooldown. Missing observations interrupt the episode.
""")
    with st.expander("Default rules and tools"):
        st.write("Eye closure triggers Warning at 0.9 s and Drowsy at 1.8 s. Yawning uses 1.2 s and 2.6 s. "
                 "The 15 s PERCLOS window starts contributing after 5 s at 30% and 50%. "
                 "Risk is a heuristic score out of 100. The alert uses these rules directly.")
        st.write("TensorFlow / Keras · MediaPipe · OpenCV · scikit-learn · NumPy · pandas · Plotly · Streamlit")
    st.subheader("Project team", anchor=False)
    team = st.session_state.get("team", [])
    if team:
        st.dataframe(pd.DataFrame(team), hide_index=True, width="stretch")
    with st.expander("Edit team for this session", expanded=not team):
        with st.form("team_form"):
            frame = pd.DataFrame(team, columns=["Name", "Role", "Student ID"], dtype="str")
            edited = st.data_editor(frame, num_rows="dynamic", hide_index=True, width="stretch")
            if st.form_submit_button("Save team"):
                st.session_state.team = edited.fillna("").to_dict("records")
                st.rerun()


routes = {
    "home": ("Dashboard", "space_dashboard", dashboard),
    "live": ("Live monitoring", "videocam", live),
    "video": ("Video analysis", "movie", video),
    "models": ("Model performance", "monitoring", performance),
    "datasets": ("Datasets", "database", datasets),
    "about": ("About project", "info", about),
}
pages = {key: st.Page(fn, title=label, url_path=key, icon=f":material/{icon}:", default=key == "home")
         for key, (label, icon, fn) in routes.items()}
page = st.navigation(list(pages.values()), position="hidden")
with st.sidebar:
    st.html('<div class="brand"><img src="/app/static/mark.svg" width="37" alt="">'
            '<span>DriveAware <b>AI</b></span></div>')
    for section, links in [("Workspace", ["home", "live", "video"]), ("Research", ["models", "datasets", "about"])]:
        st.html(f'<div class="group">{section}</div>')
        for key in links:
            with st.container(key="active" if pages[key].title == page.title else f"nav_{key}"):
                st.page_link(pages[key], width="stretch")
    st.html(f'<div class="local">{symbol("shield_lock")}<div>Local processing<small>On this computer</small></div></div>')

ready = all(ok for _, ok in components)
st.html(f'<div class="title"><h1>{escape(page.title)}</h1>'
        f'<span class="health {"ok" if ready else "missing"}">{"Model files ready" if ready else "Missing files"}</span></div>')
# Streamlit keeps custom sidebar links open. Close the mobile drawer on selection.
st.html("""
<script>
const sidebar = document.querySelector('[data-testid="stSidebar"]');
if (sidebar && !sidebar.dataset.driveNavigation) {
    sidebar.dataset.driveNavigation = 'true';
    sidebar.addEventListener('click', event => {
        if (matchMedia('(max-width: 767px)').matches && event.target.closest('a')) {
            sidebar.querySelector('[data-testid="stSidebarCollapseButton"] button')?.click();
        }
    });
}
</script>
""", unsafe_allow_javascript=True)
page.run()
