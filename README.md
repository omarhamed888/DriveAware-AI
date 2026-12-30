
# DriveAware AI — FastAPI + React

## Team Members & Contributions

The DriveAware AI project was developed collaboratively by a team of six members, with each member responsible for a specific part of the system.

| Team Member | Student ID | Role & Contributions |
|---|---|---|
| **Omar Hamed** | 412200261 | **Team Leader & MobileNetV2:** Led the team, implemented transfer learning and fine-tuning using MobileNetV2. |
| **Seif Magdy** | 412300248 | **Full-Stack Developer:** Developed the application interface and backend integration using React and FastAPI. |
| **Tayam Mohamed** | 412300199 | **Data Collection & Preprocessing:** Collected datasets, processed images, and implemented data augmentation techniques. |
| **Ahmed Fahim** | 412200004 | **Custom CNN Architecture & Training:** Designed and trained the custom CNN model from scratch. |
| **Moataz Amr** | 412300098 | **Model Evaluation & Explainability:** Evaluated model performance, analyzed results, and implemented Grad-CAM visualizations. |
| **Abdelrahman Eldaba** | 412200228 | **Real-Time Inference & Alert System:** Worked on real-time inference, drowsiness analysis, and alert system implementation. |

---

## Project Overview

A local university project for driver drowsiness detection. The original trained TensorFlow/Keras models, OpenCV/MediaPipe detection, preprocessing, temporal rules and evaluation results are retained. Only the application layer has been converted from Streamlit to FastAPI and React.

This prototype is not validated for use on public roads.

## Quick Start (Windows)

Install Python 3.11 or 3.12. Extract the ZIP and open PowerShell in the project folder.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000**. The prebuilt React interface is included in `frontend/dist`, so Node.js is not needed just to run it.

After setup you can also double-click `Run_DriveAware.cmd`. Keep the terminal open.

On macOS/Linux use:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

## Development (Two Terminals)

**Terminal 1**, in the project root:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --reload --port 8000
```

**Terminal 2** (Node.js 20.19+ or 22.12+ recommended):

```powershell
cd frontend
npm ci
npm run dev
```

Open http://127.0.0.1:5173.

Vite proxies API, media and WebSocket requests to FastAPI. To rebuild the one-port version, run `npm run build` in `frontend`, then restart FastAPI.

API documentation: http://127.0.0.1:8000/docs.

## What to Demonstrate

- **Overview:** Original saved image-test metrics, training history and available model files.
- **Live monitoring:** Browser webcam permission, selectable camera, configurable thresholds, EAR/MAR guard, annotated frames, risk readings and browser audio alerts. Use localhost (or HTTPS), start/stop explicitly and test audio first.
- **Video analysis:** Upload MP4, AVI, MOV or MKV (max 200 MB), select model, stride and scan duration. Download CSV; inspect events, timeline and first flagged frame. Sample demo repeats two examples over five seconds. The GitHub repository lacked the original two standalone sample images, so the ZIP includes clearly labeled crops from its existing Yawn-Eye sample montage as a fallback. The original sample stills take precedence if restored.
- **Model performance:** Test metrics, RGB transfer, Grad-CAM, confusion matrices, ROC and training plots.
- **Datasets:** Original cached summaries and images; rescan only after restoring both datasets.
- **About project:** Pipeline explanation and editable team information saved in browser session storage.

## Project Structure

```text
backend/       FastAPI endpoints and live WebSocket
frontend/      React + Vite + Chart.js (source and prebuilt dist)
src/           Original model inference, training and temporal analysis
models/        Trained weights, evaluation results, histories and plots
assets/        Alert audio and sample stills
static/        Existing brand and road image
scripts/       Original model verification and asset utilities
tests/         Monitoring, dataset and API tests
docs/          Discussion guide
notebooks/     Original dataset exploration
```

The first inference may take longer while TensorFlow initializes. No training or dataset download is required for the camera, video or bundled sample functionality. Raw training datasets are not included.

Keep processing local and never use this demonstration as a substitute for attentive driving.

- [Original proposal (PDF)](PROJECT_PROPOSAL.pdf)
- [Arabic discussion guide](docs/DISCUSSION_AR.md)
- [Saved evaluation results](models/evaluation_results.json)

## Verified Local Evaluation

The archived numbers below were reproduced from the current trained weights and local datasets with a classification threshold of 0.50.

| Classifier | Images | Correct | Accuracy |
|---|---|---:|---:|
| MobileNetV2 | MRL infrared eyes | 5,730 / 6,000 | 95.50% |
| Custom CNN | MRL infrared eyes | 5,162 / 6,000 | 86.03% |
| MobileNetV2 | Yawn-Eye RGB eyes | 1,165 / 1,452 | 80.23% |
| Custom CNN | Yawn-Eye RGB eyes | 1,054 / 1,452 | 72.59% |
| Yawn CNN (MobileNetV2) | Yawn-Eye faces | 194 / 215 | 90.23% |

These are image classification results. End-to-end alert precision, missed events and false alarms per hour would require separately annotated videos.

The RGB transfer test is particularly relevant to webcam use. Precision, recall and F1 use Open as the positive eye class and Yawn as the positive face class.

### Dataset Details

- **MRL Eye** (`akashshingha850/mrl-eye-dataset`) has 84,898 eye crops from 37 people. All 37 were shared across the original training and test folders. GroupShuffleSplit with seed 42 partitions them into 25 training, 6 validation and 6 test subjects. The corresponding pools contain 55,330, 6,668 and 22,900 files. The saved runs used 18,000 training and 6,000 test images per eye classifier. Preserve the original order and files to reproduce capped sampling. Missing subject prefixes cause training to stop to avoid an unverified split.

- **Yawn-Eye** (`serenaraju/yawn-eye-dataset-new`) has 2,900 RGB images. Its original test folder supplies 215 yawn classification examples. Identities may overlap across folders. The other 1,452 RGB eye crops form the separate transfer test. The full Yawn-Eye count includes both tasks.

## Pipeline and Limitations

- `src/face_detection.py` and `src/eye_detection.py` locate one face with MediaPipe FaceLandmarker. OpenCV Haar cascades are a less precise fallback without landmark ratios.
- `src/data_preprocessing.py` converts the eye crops to luminance, applies CLAHE, stacks three channels and scales pixels to [0, 1]. Each eye model takes 96 × 96 inputs and returns P(Open). The mean of 1 − P(Open) estimates closure. The yawn model takes a padded 128 × 128 RGB face.
- `src/drowsiness_detection.py` applies the default 0.50 closure and 0.55 yawn thresholds with an optional eye and mouth aspect ratio guard. Raw probabilities and final classifications can differ.
- `src/temporal_analysis.py` tracks elapsed time. Closures of 0.05–0.45 seconds count as blinks on reopening. Eye closure triggers Warning at 0.9 seconds and Drowsy at 1.8 seconds. The corresponding yawn limits are 1.2 and 2.6 seconds. Time-weighted PERCLOS uses a rolling 15-second window, begins contributing after five observed seconds and uses thresholds of 30% and 50%. Missing face or eye measurements produce UNKNOWN and reset ongoing episodes and windows. Session counts remain.
- Risk is a separate heuristic capped at 100, combining up to 60 points for continuous closure, 25 for PERCLOS and 30 for yawning. Alerts use the rules above directly. `src/alert_system.py` implements a five-second default cooldown for drowsy alerts.
- `src/video_analysis.py` handles decoding, sample playback and reports. `backend/main.py` exposes the API and WebSocket; `frontend/src/main.jsx` hosts the six pages. `notebooks/driveaware_exploration.ipynb` covers dataset exploration.

## Runtime and Datasets

On macOS or Linux use `python3.11 -m venv .venv` and `.venv/bin/python`.

The server binds to loopback. The original Windows environment used Python 3.11, TensorFlow 2.19.1, Keras 3.16.0, MediaPipe 1.5.0, OpenCV 5.1.0.95, NumPy 2.0.2.

If you use uv, install with:

```bash
uv pip install -r requirements.txt
```

Keep the three `.keras` files and `models/face_landmarker.task` together.

If the task bundle is missing, restore the [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) asset with:

```bash
python -c "from src.face_detection import ensure_face_landmarker_model; print(ensure_face_landmarker_model())"
```

For training, rescanning and verification, extract [MRL Eye](https://www.kaggle.com/datasets/akashshingha850/mrl-eye-dataset) into `datasets/mrl_eye/` and [Yawn-Eye](https://www.kaggle.com/datasets/serenaraju/yawn-eye-dataset-new) into `datasets/yawn_eye/`.

Raw datasets are excluded from Git.

The sample demo prefers the original Yawn-Eye test stills if present; otherwise it uses two crops from the repository’s archived sample montage, included under `assets/demo/`.

Uploads and camera mode work without the datasets.

## Checks and Training

Use the environment's Python for these commands. On Windows, replace `python` below with `.\.venv\Scripts\python.exe` when the environment is not activated.

The tests and model inspection work without raw datasets. Only the last command needs both full datasets.

None of these commands overwrites trained files.

```bash
python -m unittest discover -s tests -v
python -m scripts.inspect_models
python -m scripts.inspect_models mobile --layers
python -m scripts.verify_models
```

The following commands regenerate outputs. Back up existing models and plots before training.

Training uses a custom convolutional network and ImageNet transfer learning with fine-tuning. Optional EfficientNetB0 is available through `--model efficientnetb0`.

The original alert WAV is included and can be regenerated with:

```bash
python scripts/generate_assets.py
```

```bash
python -m src.train --inspect-only
python -m src.train --model all --max-train-samples 18000 --max-eval-samples 6000 --epochs-custom 8 --epochs-mobilenet 5 --finetune-epochs 4 --epochs-yawn 14
```

Retraining can yield different results. Inspect `models/evaluation_results.json`, `models/histories/` and `models/plots/` after a run.

---

**DriveAware AI — Driver Drowsiness Detection System**

Developed as a university project by the DriveAware AI team.
