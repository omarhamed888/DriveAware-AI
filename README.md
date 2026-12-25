# DriveAware AI — Driver Drowsiness Detection Using CNN

A university Deep Learning & Computer Vision project that detects driver fatigue in real time by classifying eye state (**Open vs. Closed**) and yawning (**Yawn vs. No Yawn**) across consecutive frames using Convolutional Neural Networks (CNN), OpenCV, MediaPipe, and a modern dark-navy Streamlit automotive dashboard.

---

## Key Features

- **Dual Eye-State CNN Benchmarks**
  - **Custom CNN** built from scratch (Conv2D, BatchNorm, ReLU, MaxPooling, Dropout, GlobalAveragePooling2D).
  - **MobileNetV2 Transfer Learning** (ImageNet pretrained backbone, two-stage head training + fine-tuning top 30 non-BN layers).
  - Optional **EfficientNetB0** comparison script.
- **Dedicated Yawning Detection CNN** (MobileNetV2 transfer learning trained on MediaPipe face-cropped ROIs for `Yawn` vs `No Yawn`).
- **Leakage-Free Subject-Disjoint Splits**: Detects subject IDs (`sXXXX_*`) in the MRL Eye Dataset and overrides the random Kaggle pre-split using `GroupShuffleSplit` so unseen drivers are strictly held out for validation and testing.
- **IR-to-RGB Domain Adaptation**: Aligns near-infrared MRL training eye images with live RGB webcam eye crops using luminance conversion and local **CLAHE** contrast equalization.
- **Explainable AI (Grad-CAM)**: Generates real heatmaps highlighting the eyelid/mouth regions driving predictions.
- **Time-Based Temporal Analysis**: Tracks real elapsed duration and rolling **PERCLOS** across frames (`NORMAL` / `WARNING` / `DROWSY`) so brief natural blinks (< 0.45s) never trigger false alarms.
- **Cooldown-Controlled Alerts**: Clear visual status banners + toggleable synthesized audio chime (`assets/alert.wav`).
- **Modern Automotive Dashboard (Streamlit)**: Home Dashboard, Live Webcam Monitoring, Uploaded Video Analysis (with Plotly timeline & CSV export), Model Performance, Dataset Overview, and editable About/Team page.

---

## Project Structure

```text
CNN/
├── app.py                        # Modern dark-navy Streamlit dashboard
├── requirements.txt              # Python dependencies
├── assets/
│   ├── alert.wav                 # Synthesized dual-tone automotive warning chime
│   └── styles.css                # Custom dark automotive UI styles
├── datasets/
│   ├── mrl_eye/                  # MRL Eye Dataset (84,898 IR eye images)
│   └── yawn_eye/                 # Yawn Eye Dataset (Open, Closed, yawn, no_yawn)
├── models/                       # Saved .keras models, histories, JSON metrics & plots
│   ├── custom_cnn_eye.keras
│   ├── mobilenetv2_eye.keras
│   ├── yawn_cnn.keras
│   ├── face_landmarker.task
│   ├── evaluation_results.json
│   ├── dataset_summary.json
│   ├── histories/
│   └── plots/
├── src/
│   ├── config.py                 # Paths, image sizes & temporal thresholds
│   ├── data_preprocessing.py     # CLAHE IR-to-RGB alignment & augmentation
│   ├── dataset_loader.py         # Real dataset inspection, GroupShuffleSplit & tf.data
│   ├── cnn_model.py              # Custom CNN & Yawn CNN architectures
│   ├── transfer_learning.py      # MobileNetV2 & optional EfficientNetB0
│   ├── train.py                  # Full CLI training & evaluation pipeline
│   ├── evaluation.py             # Metrics, confusion matrices, ROC curves & Grad-CAM
│   ├── face_detection.py         # MediaPipe FaceLandmarker (with OpenCV Haar fallback)
│   ├── eye_detection.py          # Eye/mouth ROI extraction + EAR/MAR calculation
│   ├── temporal_analysis.py      # Time-based NORMAL / WARNING / DROWSY state machine
│   ├── alert_system.py           # Cooldown-controlled visual & audio alerts
│   └── drowsiness_detection.py   # Unified frame/video inference engine
├── scripts/
│   └── generate_assets.py        # Generates assets/alert.wav
└── notebooks/
    └── driveaware_exploration.ipynb
```

---

## Setup & Installation

```bash
# 1. Create & activate Python 3.11 virtual environment
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Generate audio alert chime (already included in assets/)
python scripts/generate_assets.py
```

---

## Datasets

1. **MRL Eye Dataset** (`akashshingha850/mrl-eye-dataset`): ~84,898 near-infrared eye images (`awake`/`sleepy`). Extract into `datasets/mrl_eye/`.
2. **Yawn Eye Dataset** (`serenaraju/yawn-eye-dataset-new`): RGB images across `Open`, `Closed`, `yawn`, `no_yawn`. Extract into `datasets/yawn_eye/`.

Inspect dataset counts, metadata, and class distribution plots:
```bash
python -m src.train --inspect-only
```

---

## Training the Models

Train all three core models (Custom CNN, MobileNetV2 transfer learning + fine-tuning, and Yawn CNN):
```bash
python -m src.train --model all --epochs-custom 8 --epochs-mobilenet 5 --finetune-epochs 3 --epochs-yawn 14
```

Optional faster run on a student laptop CPU (stratified cap on MRL train set; held-out subject-disjoint test set stays clean):
```bash
python -m src.train --model custom_cnn --max-train-samples 16000 --max-eval-samples 5000 --epochs-custom 8
python -m src.train --model mobilenetv2 --max-train-samples 16000 --max-eval-samples 5000 --epochs-mobilenet 5 --finetune-epochs 3
python -m src.train --model yawn_cnn --epochs-yawn 14
```

---

## Running the Dashboard

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal (default: `http://localhost:8501`).

- If no webcam is available, open **Video Analysis** and upload any `.mp4`, `.avi`, `.mov`, or `.mkv` video clip.
- Audio alerts can be enabled or disabled inside **Live Monitoring → Monitoring Settings & Thresholds**.

---

## Honesty & Evaluation Policy

All reported metrics, confusion matrices, learning curves, ROC curves, and Grad-CAM heatmaps are produced directly by training and evaluating the real models on the downloaded datasets. No simulated metrics or random predictions are used.
