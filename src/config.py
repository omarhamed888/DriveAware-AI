"""Central configuration for DriveAware AI."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
DATASETS_DIR = ROOT_DIR / "datasets"
MRL_DATASET_DIR = DATASETS_DIR / "mrl_eye"
YAWN_DATASET_DIR = DATASETS_DIR / "yawn_eye"

MODELS_DIR = ROOT_DIR / "models"
PLOTS_DIR = MODELS_DIR / "plots"
ASSETS_DIR = ROOT_DIR / "assets"
NOTEBOOKS_DIR = ROOT_DIR / "notebooks"

ALERT_WAV_PATH = ASSETS_DIR / "alert.wav"
STYLES_CSS_PATH = ASSETS_DIR / "styles.css"
FACE_LANDMARKER_MODEL_PATH = MODELS_DIR / "face_landmarker.task"

# Saved Keras model paths
CUSTOM_CNN_EYE_PATH = MODELS_DIR / "custom_cnn_eye.keras"
MOBILENETV2_EYE_PATH = MODELS_DIR / "mobilenetv2_eye.keras"
EFFICIENTNETB0_EYE_PATH = MODELS_DIR / "efficientnetb0_eye.keras"
YAWN_CNN_PATH = MODELS_DIR / "yawn_cnn.keras"

# Real evaluation & metadata artifacts (never fabricated)
EVALUATION_RESULTS_PATH = MODELS_DIR / "evaluation_results.json"
DATASET_SUMMARY_PATH = MODELS_DIR / "dataset_summary.json"
TRAINING_HISTORY_DIR = MODELS_DIR / "histories"

# ---------------------------------------------------------------------------
# Image & model settings
# ---------------------------------------------------------------------------
EYE_IMG_SIZE = (96, 96)       # Shared size compatible with Custom CNN, MobileNetV2, EfficientNetB0
YAWN_IMG_SIZE = (128, 128)    # Mouth / lower-face crop resolution for yawning classifier
CHANNELS = 3                  # 3-channel (grayscale stacked to RGB for eye IR-to-RGB alignment)

EYE_CLASS_NAMES = ["Closed", "Open"]      # Binary: 0 = Closed/Sleepy, 1 = Open/Awake
YAWN_CLASS_NAMES = ["No Yawn", "Yawn"]    # Binary: 0 = No Yawn, 1 = Yawn

RANDOM_SEED = 42
BATCH_SIZE = 64

# ---------------------------------------------------------------------------
# Temporal analysis & alert thresholds (defaults; configurable in GUI)
# ---------------------------------------------------------------------------
@dataclass
class MonitoringConfig:
    """Configurable thresholds for real-time and video drowsiness monitoring."""

    eye_closed_threshold: float = 0.50       # P(Closed) >= threshold counts as closed
    yawn_threshold: float = 0.55             # P(Yawn) >= threshold counts as yawning
    use_ear_fusion: bool = True              # Optional geometric EAR/MAR sanity cue
    ear_closed_threshold: float = 0.21       # Eye Aspect Ratio below this suggests closed
    mar_yawn_threshold: float = 0.60         # Mouth Aspect Ratio above this suggests open mouth/yawn

    # Time-based windows (seconds) so normal blinks (~0.1-0.4s) never trigger alerts
    blink_max_seconds: float = 0.45
    eye_warning_seconds: float = 0.90        # Sustained closed eyes -> WARNING
    eye_drowsy_seconds: float = 1.80         # Sustained closed eyes -> DROWSY
    yawn_warning_seconds: float = 1.20       # Sustained yawning -> WARNING
    yawn_drowsy_seconds: float = 2.60        # Prolonged yawning -> DROWSY

    # Rolling fatigue window (PERCLOS-like metric)
    window_seconds: float = 15.0
    perclos_warning: float = 0.30            # 30% closed in rolling window -> WARNING
    perclos_drowsy: float = 0.50             # 50% closed in rolling window -> DROWSY

    # Alert behavior
    alert_cooldown_seconds: float = 5.0
    audio_enabled: bool = True


# Supported image extensions
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def ensure_directories() -> None:
    """Create required output directories without touching existing datasets."""
    for directory in (DATASETS_DIR, MODELS_DIR, PLOTS_DIR, TRAINING_HISTORY_DIR, ASSETS_DIR, NOTEBOOKS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
