"""Model evaluation, dark-themed comparison charts, and Grad-CAM explainability."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from .config import EVALUATION_RESULTS_PATH, PLOTS_DIR

# Automotive dark-navy visual palette matching the Streamlit dashboard
BG_DARK = "#0A1120"
PANEL_DARK = "#111B2E"
TEXT_LIGHT = "#E6EDF7"
TEXT_MUTED = "#8FA3BF"
CYAN = "#22D3EE"
BLUE = "#3B82F6"
EMERALD = "#10B981"
AMBER = "#F59E0B"
RED = "#EF4444"
GRID_COLOR = "#1E2D4A"


def _apply_dark_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": BG_DARK,
        "axes.facecolor": PANEL_DARK,
        "axes.edgecolor": GRID_COLOR,
        "axes.labelcolor": TEXT_LIGHT,
        "text.color": TEXT_LIGHT,
        "xtick.color": TEXT_MUTED,
        "ytick.color": TEXT_MUTED,
        "grid.color": GRID_COLOR,
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "legend.facecolor": PANEL_DARK,
        "legend.edgecolor": GRID_COLOR,
        "font.size": 10,
    })


def evaluate_binary_model(
    model,
    dataset,
    class_names: List[str],
    model_key: str,
    model_display_name: str,
    split_name: str = "test",
    threshold: float = 0.5,
) -> Dict[str, object]:
    """Run real inference on a tf.data.Dataset and compute full classification metrics."""
    y_true_chunks = []
    y_prob_chunks = []

    for x_batch, y_batch in dataset:
        preds = model.predict(x_batch, verbose=0).reshape(-1)
        y_prob_chunks.append(preds)
        y_true_chunks.append(y_batch.numpy().reshape(-1).astype(int))

    y_true = np.concatenate(y_true_chunks)
    y_prob = np.concatenate(y_prob_chunks)
    y_pred = (y_prob >= threshold).astype(int)

    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    try:
        auc = float(roc_auc_score(y_true, y_prob))
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        # Downsample ROC points for compact JSON storage
        step = max(1, len(fpr) // 120)
        roc_data = {"fpr": fpr[::step].round(5).tolist(), "tpr": tpr[::step].round(5).tolist()}
    except Exception:
        auc = 0.0
        roc_data = {"fpr": [], "tpr": []}

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0)

    # Save confusion matrix figure
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    cm_path = PLOTS_DIR / f"cm_{model_key}.png"
    plot_confusion_matrix(np.array(cm), class_names, f"{model_display_name} — Confusion Matrix ({split_name})", cm_path)

    return {
        "model_key": model_key,
        "display_name": model_display_name,
        "split": split_name,
        "num_samples": int(len(y_true)),
        "threshold": float(threshold),
        "class_names": class_names,
        "accuracy": round(acc, 5),
        "precision": round(prec, 5),
        "recall": round(rec, 5),
        "f1_score": round(f1, 5),
        "macro_f1": round(macro_f1, 5),
        "roc_auc": round(auc, 5),
        "confusion_matrix": cm,
        "classification_report": report,
        "roc_curve": roc_data,
        "confusion_matrix_plot": str(cm_path.relative_to(PLOTS_DIR.parent.parent)),
        "parameters": int(model.count_params()),
    }


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    title: str,
    output_path: Path,
) -> Path:
    """Save a crisp dark-themed confusion matrix heatmap."""
    _apply_dark_style()
    fig, ax = plt.subplots(figsize=(5.6, 4.6), dpi=140)
    cm_pct = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1.0) * 100.0
    annot = np.array([[f"{cm[i, j]:,}\n({cm_pct[i, j]:.1f}%)" for j in range(cm.shape[1])] for i in range(cm.shape[0])])

    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap=sns.color_palette("Blues", as_cmap=True),
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=True,
        linewidths=1.2,
        linecolor=BG_DARK,
        ax=ax,
        annot_kws={"size": 11, "weight": "bold"},
    )
    ax.set_xlabel("Predicted Label", labelpad=10)
    ax.set_ylabel("True Label", labelpad=10)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12, color=TEXT_LIGHT)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, facecolor=BG_DARK, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_training_history(history_dict: Dict[str, List[float]], title: str, output_path: Path) -> Path:
    """Plot actual epoch-by-epoch training & validation accuracy and loss curves."""
    _apply_dark_style()
    epochs = list(range(1, len(history_dict.get("loss", [])) + 1))
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3), dpi=140)

    # Accuracy
    ax = axes[0]
    if "accuracy" in history_dict:
        ax.plot(epochs, history_dict["accuracy"], color=CYAN, linewidth=2.2, marker="o", markersize=4, label="Train Accuracy")
    if "val_accuracy" in history_dict:
        ax.plot(epochs, history_dict["val_accuracy"], color=BLUE, linewidth=2.2, marker="s", markersize=4, linestyle="--", label="Val Accuracy")
    ax.set_title(f"{title} — Accuracy", fontweight="bold", pad=10)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.0, 1.02)
    ax.grid(True, alpha=0.5)
    ax.legend()

    # Loss
    ax = axes[1]
    if "loss" in history_dict:
        ax.plot(epochs, history_dict["loss"], color=AMBER, linewidth=2.2, marker="o", markersize=4, label="Train Loss")
    if "val_loss" in history_dict:
        ax.plot(epochs, history_dict["val_loss"], color=RED, linewidth=2.2, marker="s", markersize=4, linestyle="--", label="Val Loss")
    ax.set_title(f"{title} — Loss", fontweight="bold", pad=10)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Binary Cross-Entropy Loss")
    ax.grid(True, alpha=0.5)
    ax.legend()

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, facecolor=BG_DARK, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_model_comparison(results: Dict[str, dict], output_path: Path) -> Optional[Path]:
    """Create side-by-side bar comparison across all evaluated eye-state models."""
    eye_models = [v for k, v in results.items() if k in ("custom_cnn_eye", "mobilenetv2_eye", "efficientnetb0_eye")]
    if len(eye_models) < 2:
        return None

    _apply_dark_style()
    metrics = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    colors = [CYAN, BLUE, EMERALD]

    x = np.arange(len(metrics))
    width = 0.72 / len(eye_models)

    fig, ax = plt.subplots(figsize=(10.2, 4.8), dpi=140)
    for idx, res in enumerate(eye_models):
        vals = [res.get(m, 0.0) * 100.0 for m in metrics]
        bars = ax.bar(x + (idx - (len(eye_models) - 1) / 2.0) * width, vals, width, label=res["display_name"], color=colors[idx % len(colors)], edgecolor=BG_DARK, linewidth=0.8)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2.0, v + 0.6, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=TEXT_LIGHT)

    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontweight="bold")
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 108)
    ax.set_title("Eye-State Model Comparison on Held-Out Test Set", fontsize=13, fontweight="bold", pad=12)
    ax.grid(True, axis="y", alpha=0.5)
    ax.legend(loc="lower right")

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, facecolor=BG_DARK, bbox_inches="tight")
    plt.close(fig)
    return output_path


def compute_gradcam_heatmap(
    model,
    img_array: np.ndarray,
    preferred_layer_name: str = "last_conv",
) -> Optional[np.ndarray]:
    """Compute a normalized [0, 1] Grad-CAM heatmap for a single preprocessed image (H, W, 3).

    Works for both flat Custom CNNs (containing `last_conv`) and nested transfer-learning
    models (MobileNetV2 / EfficientNetB0) by differentiating the classification head with
    respect to the backbone's final spatial activation tensor.
    """
    import tensorflow as tf

    inp = np.expand_dims(img_array.astype(np.float32), axis=0)
    inp_tensor = tf.convert_to_tensor(inp)

    # Case 1: Flat model with direct convolutional layer (`last_conv`)
    layer_names = [l.name for l in model.layers]
    if preferred_layer_name in layer_names:
        grad_model = tf.keras.Model(
            inputs=model.inputs,
            outputs=[model.get_layer(preferred_layer_name).output, model.output],
        )
        with tf.GradientTape() as tape:
            conv_out, preds = grad_model(inp_tensor, training=False)
            score = preds[:, 0]
        grads = tape.gradient(score, conv_out)
        if grads is None:
            return None
        weights = tf.reduce_mean(grads, axis=(0, 1, 2))
        cam = tf.reduce_sum(conv_out[0] * weights, axis=-1).numpy()
        cam = np.maximum(cam, 0.0)
        if cam.max() > 1e-8:
            cam = cam / cam.max()
        return np.clip(cv2.resize(cam, (img_array.shape[1], img_array.shape[0]), interpolation=cv2.INTER_CUBIC), 0.0, 1.0)

    # Case 2: Nested transfer-learning backbone (MobileNetV2 / EfficientNetB0)
    backbone = None
    backbone_idx = -1
    for i, layer in enumerate(model.layers):
        if isinstance(layer, tf.keras.Model) and any(k in layer.name.lower() for k in ("mobilenet", "efficientnet")):
            backbone = layer
            backbone_idx = i
            break

    if backbone is None:
        return None

    # Forward through pre-backbone layers (augmentation skipped at training=False, rescaling applied)
    x = inp_tensor
    for layer in model.layers[1:backbone_idx]:
        x = layer(x, training=False)

    with tf.GradientTape() as tape:
        conv_out = backbone(x, training=False)
        tape.watch(conv_out)
        h = conv_out
        for layer in model.layers[backbone_idx + 1:]:
            h = layer(h, training=False)
        score = h[:, 0]

    grads = tape.gradient(score, conv_out)
    if grads is None:
        return None
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))
    cam = tf.reduce_sum(conv_out[0] * weights, axis=-1).numpy()
    cam = np.maximum(cam, 0.0)
    if cam.max() > 1e-8:
        cam = cam / cam.max()
    return np.clip(cv2.resize(cam, (img_array.shape[1], img_array.shape[0]), interpolation=cv2.INTER_CUBIC), 0.0, 1.0)


def overlay_gradcam(img_float01: np.ndarray, heatmap: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend a Grad-CAM heatmap onto an RGB image [0, 1] and return uint8 RGB."""
    base = np.clip(img_float01 * 255.0, 0, 255).astype(np.uint8)
    hm_u8 = np.clip(heatmap * 255.0, 0, 255).astype(np.uint8)
    colored_bgr = cv2.applyColorMap(hm_u8, cv2.COLORMAP_JET)
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(base, 1.0 - alpha, colored_rgb, alpha, 0)


def generate_gradcam_gallery(
    model,
    sample_items: List[Tuple[np.ndarray, int, str]],
    class_names: List[str],
    title: str,
    output_path: Path,
) -> Optional[Path]:
    """Generate a real Grad-CAM gallery figure from held-out test samples."""
    if not sample_items:
        return None
    _apply_dark_style()
    n = min(len(sample_items), 6)
    fig, axes = plt.subplots(2, n, figsize=(2.35 * n, 5.5), dpi=140)
    if n == 1:
        axes = np.array([[axes[0]], [axes[1]]])

    for i in range(n):
        img, true_label, _ = sample_items[i]
        pred_prob = float(model.predict(np.expand_dims(img, axis=0), verbose=0)[0, 0])
        pred_label = 1 if pred_prob >= 0.5 else 0
        conf = pred_prob if pred_label == 1 else (1.0 - pred_prob)
        hm = compute_gradcam_heatmap(model, img)

        axes[0, i].imshow(np.clip(img, 0, 1))
        axes[0, i].set_title(f"True: {class_names[true_label]}", fontsize=9, color=TEXT_LIGHT, pad=6)
        axes[0, i].axis("off")

        if hm is not None:
            over = overlay_gradcam(img, hm, alpha=0.45)
            axes[1, i].imshow(over)
        else:
            axes[1, i].imshow(np.clip(img, 0, 1))
        color = EMERALD if pred_label == true_label else RED
        axes[1, i].set_title(f"Pred: {class_names[pred_label]} ({conf*100:.1f}%)", fontsize=8.8, color=color, fontweight="bold", pad=6)
        axes[1, i].axis("off")

    fig.suptitle(title, fontsize=12.5, fontweight="bold", color=TEXT_LIGHT, y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.subplots_adjust(hspace=0.28)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, facecolor=BG_DARK, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_evaluation_results(results: Dict[str, dict], path: Path = EVALUATION_RESULTS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = {}
    if path.exists():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}
    existing.update(results)
    path.write_text(json.dumps(existing, indent=2), encoding="utf-8")


def load_evaluation_results(path: Path = EVALUATION_RESULTS_PATH) -> Dict[str, dict]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
