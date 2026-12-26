"""Training & evaluation pipeline for DriveAware AI CNN models.

Usage examples:
    python -m src.train --model all --epochs-custom 8 --epochs-mobilenet 6 --finetune-epochs 4 --epochs-yawn 12
    python -m src.train --model custom_cnn --max-train-samples 16000 --epochs-custom 8
    python -m src.train --model mobilenetv2 --max-train-samples 16000 --epochs-mobilenet 5 --finetune-epochs 3
    python -m src.train --model yawn_cnn --epochs-yawn 14
    python -m src.train --inspect-only
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from .cnn_model import build_custom_eye_cnn, build_yawn_cnn
from .config import (
    BATCH_SIZE,
    CUSTOM_CNN_EYE_PATH,
    EFFICIENTNETB0_EYE_PATH,
    EYE_CLASS_NAMES,
    EYE_IMG_SIZE,
    MOBILENETV2_EYE_PATH,
    PLOTS_DIR,
    RANDOM_SEED,
    TRAINING_HISTORY_DIR,
    YAWN_CLASS_NAMES,
    YAWN_CNN_PATH,
    YAWN_IMG_SIZE,
    ensure_directories,
)
from .data_preprocessing import load_and_preprocess_eye_file, load_and_preprocess_yawn_file
from .dataset_loader import (
    build_eye_tf_dataset,
    build_yawn_tf_dataset,
    generate_dataset_summary_and_plots,
    make_leakage_free_mrl_splits,
    make_yawn_splits,
    scan_mrl_dataset,
    scan_yawn_dataset,
)
from .evaluation import (
    evaluate_binary_model,
    generate_gradcam_gallery,
    load_evaluation_results,
    plot_model_comparison,
    plot_training_history,
    save_evaluation_results,
)
from .transfer_learning import (
    build_efficientnetb0_eye_model,
    build_mobilenetv2_eye_model,
    build_mobilenetv2_yawn_model,
    unfreeze_top_layers,
)


def _merge_histories(h1: dict, h2: dict | None = None) -> Dict[str, List[float]]:
    merged: Dict[str, List[float]] = {}
    for k, vals in h1.items():
        merged[k] = [round(float(v), 6) for v in vals]
    if h2:
        for k, vals in h2.items():
            merged.setdefault(k, [])
            merged[k].extend([round(float(v), 6) for v in vals])
    return merged


def _pick_gradcam_samples(paths: List[str], labels: List[int], is_eye: bool = True, per_class: int = 3) -> List[Tuple[np.ndarray, int, str]]:
    items: List[Tuple[np.ndarray, int, str]] = []
    for target in (0, 1):
        chosen = [p for p, y in zip(paths, labels) if y == target][:per_class]
        for p in chosen:
            try:
                img = load_and_preprocess_eye_file(p, EYE_IMG_SIZE) if is_eye else load_and_preprocess_yawn_file(p, YAWN_IMG_SIZE)
                items.append((img, target, p))
            except Exception:
                continue
    return items


def _save_history_and_plot(model_key: str, display_name: str, history_dict: Dict[str, List[float]], elapsed_s: float) -> str:
    TRAINING_HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    hist_path = TRAINING_HISTORY_DIR / f"history_{model_key}.json"
    hist_path.write_text(json.dumps({"model_key": model_key, "display_name": display_name, "elapsed_seconds": round(elapsed_s, 1), "history": history_dict}, indent=2), encoding="utf-8")
    plot_path = PLOTS_DIR / f"history_{model_key}.png"
    plot_training_history(history_dict, display_name, plot_path)
    return str(plot_path.relative_to(PLOTS_DIR.parent.parent))


def _make_callbacks(model_path: Path, patience: int = 3):
    import tensorflow as tf

    return [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(model_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=1,
        ),
    ]


def train_custom_eye_cnn(splits: dict, epochs: int, batch_size: int, max_train: int | None, max_eval: int | None, yawn_eye_records=None):
    import tensorflow as tf

    print("\n" + "=" * 68)
    print("Training Model 1: Custom CNN (Eye State — Open vs Closed)")
    print("=" * 68)
    t0 = time.time()

    tr_p, tr_y, tr_s = splits["train"]
    va_p, va_y, va_s = splits["val"]
    te_p, te_y, te_s = splits["test"]

    train_ds = build_eye_tf_dataset(tr_p, tr_y, batch_size=batch_size, shuffle=True, max_samples=max_train, seed=RANDOM_SEED)
    val_ds = build_eye_tf_dataset(va_p, va_y, batch_size=batch_size, shuffle=False, max_samples=max_eval, seed=RANDOM_SEED)
    test_ds = build_eye_tf_dataset(te_p, te_y, batch_size=batch_size, shuffle=False, max_samples=max_eval, seed=RANDOM_SEED)

    model = build_custom_eye_cnn(use_augmentation=True)
    model.summary()

    hist = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=_make_callbacks(CUSTOM_CNN_EYE_PATH, patience=3))
    elapsed = time.time() - t0

    # Reload best checkpoint saved by ModelCheckpoint
    best_model = tf.keras.models.load_model(str(CUSTOM_CNN_EYE_PATH), compile=False)
    best_model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

    history_dict = _merge_histories(hist.history)
    hist_plot = _save_history_and_plot("custom_cnn_eye", "Custom CNN", history_dict, elapsed)

    res = evaluate_binary_model(best_model, test_ds, EYE_CLASS_NAMES, "custom_cnn_eye", "Custom CNN", split_name="MRL Subject-Disjoint Test")
    res["history_plot"] = hist_plot
    res["training_seconds"] = round(elapsed, 1)
    res["train_samples_used"] = int(min(len(tr_p), max_train) if max_train else len(tr_p))
    res["train_subjects"] = len(tr_s)
    res["val_subjects"] = len(va_s)
    res["test_subjects"] = len(te_s)

    # Grad-CAM on real held-out test samples
    gcam_samples = _pick_gradcam_samples(te_p, te_y, is_eye=True, per_class=3)
    gcam_path = PLOTS_DIR / "gradcam_custom_cnn_eye.png"
    generate_gradcam_gallery(best_model, gcam_samples, EYE_CLASS_NAMES, "Grad-CAM — Custom CNN (Unseen Test Eyes)", gcam_path)
    res["gradcam_plot"] = str(gcam_path.relative_to(PLOTS_DIR.parent.parent))

    # Optional cross-domain RGB eye check on Yawn Eye Dataset's Open/Closed folders
    if yawn_eye_records:
        yp = [r[0] for r in yawn_eye_records]
        yy = [r[1] for r in yawn_eye_records]
        cross_ds = build_eye_tf_dataset(yp, yy, batch_size=batch_size, shuffle=False, max_samples=min(len(yp), 1500))
        cross_res = evaluate_binary_model(best_model, cross_ds, EYE_CLASS_NAMES, "custom_cnn_eye_rgb_cross", "Custom CNN (RGB Cross-Domain)", split_name="Yawn-Eye RGB")
        res["cross_domain_rgb"] = {
            "accuracy": cross_res["accuracy"],
            "f1_score": cross_res["f1_score"],
            "num_samples": cross_res["num_samples"],
        }

    save_evaluation_results({"custom_cnn_eye": res})
    print(f"Custom CNN saved -> {CUSTOM_CNN_EYE_PATH} | Test Acc: {res['accuracy']*100:.2f}% | F1: {res['f1_score']*100:.2f}%")
    return res


def train_mobilenetv2_eye(splits: dict, head_epochs: int, finetune_epochs: int, batch_size: int, max_train: int | None, max_eval: int | None, yawn_eye_records=None):
    import tensorflow as tf

    print("\n" + "=" * 68)
    print("Training Model 2: MobileNetV2 Transfer Learning (Open vs Closed)")
    print("=" * 68)
    t0 = time.time()

    tr_p, tr_y, tr_s = splits["train"]
    va_p, va_y, va_s = splits["val"]
    te_p, te_y, te_s = splits["test"]

    train_ds = build_eye_tf_dataset(tr_p, tr_y, batch_size=batch_size, shuffle=True, max_samples=max_train, seed=RANDOM_SEED)
    val_ds = build_eye_tf_dataset(va_p, va_y, batch_size=batch_size, shuffle=False, max_samples=max_eval, seed=RANDOM_SEED)
    test_ds = build_eye_tf_dataset(te_p, te_y, batch_size=batch_size, shuffle=False, max_samples=max_eval, seed=RANDOM_SEED)

    model = build_mobilenetv2_eye_model(use_augmentation=True, base_trainable=False, learning_rate=5e-4)

    # Stage 1: Train classification head with frozen backbone
    print("\n[Stage 1] Training MobileNetV2 classification head (frozen backbone)...")
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=head_epochs, callbacks=_make_callbacks(MOBILENETV2_EYE_PATH, patience=2))

    # Stage 2: Fine-tune top 30 layers with low learning rate
    h2_dict = None
    if finetune_epochs > 0:
        print("\n[Stage 2] Fine-tuning last 30 backbone layers except BatchNorm of MobileNetV2 (lr=1e-5)...")
        model = unfreeze_top_layers(model, "mobilenetv2", unfreeze_last_n=30, fine_tune_lr=1e-5)
        h2 = model.fit(train_ds, validation_data=val_ds, epochs=finetune_epochs, callbacks=_make_callbacks(MOBILENETV2_EYE_PATH, patience=2))
        h2_dict = h2.history

    elapsed = time.time() - t0
    best_model = tf.keras.models.load_model(str(MOBILENETV2_EYE_PATH), compile=False)
    best_model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

    history_dict = _merge_histories(h1.history, h2_dict)
    hist_plot = _save_history_and_plot("mobilenetv2_eye", "MobileNetV2", history_dict, elapsed)

    res = evaluate_binary_model(best_model, test_ds, EYE_CLASS_NAMES, "mobilenetv2_eye", "MobileNetV2", split_name="MRL Subject-Disjoint Test")
    res["history_plot"] = hist_plot
    res["training_seconds"] = round(elapsed, 1)
    res["train_samples_used"] = int(min(len(tr_p), max_train) if max_train else len(tr_p))
    res["stage1_epochs"] = head_epochs
    res["stage2_finetune_epochs"] = finetune_epochs
    res["train_subjects"] = len(tr_s)
    res["val_subjects"] = len(va_s)
    res["test_subjects"] = len(te_s)

    # Grad-CAM on real held-out test samples
    gcam_samples = _pick_gradcam_samples(te_p, te_y, is_eye=True, per_class=3)
    gcam_path = PLOTS_DIR / "gradcam_mobilenetv2_eye.png"
    generate_gradcam_gallery(best_model, gcam_samples, EYE_CLASS_NAMES, "Grad-CAM — MobileNetV2 (Unseen Test Eyes)", gcam_path)
    res["gradcam_plot"] = str(gcam_path.relative_to(PLOTS_DIR.parent.parent))

    if yawn_eye_records:
        yp = [r[0] for r in yawn_eye_records]
        yy = [r[1] for r in yawn_eye_records]
        cross_ds = build_eye_tf_dataset(yp, yy, batch_size=batch_size, shuffle=False, max_samples=min(len(yp), 1500))
        cross_res = evaluate_binary_model(best_model, cross_ds, EYE_CLASS_NAMES, "mobilenetv2_eye_rgb_cross", "MobileNetV2 (RGB Cross-Domain)", split_name="Yawn-Eye RGB")
        res["cross_domain_rgb"] = {
            "accuracy": cross_res["accuracy"],
            "f1_score": cross_res["f1_score"],
            "num_samples": cross_res["num_samples"],
        }

    save_evaluation_results({"mobilenetv2_eye": res})
    print(f"MobileNetV2 saved -> {MOBILENETV2_EYE_PATH} | Test Acc: {res['accuracy']*100:.2f}% | F1: {res['f1_score']*100:.2f}%")
    return res


def train_efficientnetb0_eye(splits: dict, epochs: int, batch_size: int, max_train: int | None, max_eval: int | None):
    import tensorflow as tf

    print("\n" + "=" * 68)
    print("Training Optional Model: EfficientNetB0 Transfer Learning")
    print("=" * 68)
    t0 = time.time()

    tr_p, tr_y, tr_s = splits["train"]
    va_p, va_y, va_s = splits["val"]
    te_p, te_y, te_s = splits["test"]

    train_ds = build_eye_tf_dataset(tr_p, tr_y, batch_size=batch_size, shuffle=True, max_samples=max_train, seed=RANDOM_SEED)
    val_ds = build_eye_tf_dataset(va_p, va_y, batch_size=batch_size, shuffle=False, max_samples=max_eval, seed=RANDOM_SEED)
    test_ds = build_eye_tf_dataset(te_p, te_y, batch_size=batch_size, shuffle=False, max_samples=max_eval, seed=RANDOM_SEED)

    model = build_efficientnetb0_eye_model(use_augmentation=True, base_trainable=False, learning_rate=5e-4)
    hist = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=_make_callbacks(EFFICIENTNETB0_EYE_PATH, patience=2))
    elapsed = time.time() - t0

    best_model = tf.keras.models.load_model(str(EFFICIENTNETB0_EYE_PATH), compile=False)
    best_model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

    history_dict = _merge_histories(hist.history)
    hist_plot = _save_history_and_plot("efficientnetb0_eye", "EfficientNetB0", history_dict, elapsed)

    res = evaluate_binary_model(best_model, test_ds, EYE_CLASS_NAMES, "efficientnetb0_eye", "EfficientNetB0", split_name="MRL Subject-Disjoint Test")
    res["history_plot"] = hist_plot
    res["training_seconds"] = round(elapsed, 1)
    res["train_samples_used"] = int(min(len(tr_p), max_train) if max_train else len(tr_p))

    save_evaluation_results({"efficientnetb0_eye": res})
    print(f"EfficientNetB0 saved -> {EFFICIENTNETB0_EYE_PATH} | Test Acc: {res['accuracy']*100:.2f}%")
    return res


def _load_face_cropped_yawn_arrays(paths: List[str], labels: List[int], detector) -> Tuple[np.ndarray, np.ndarray]:
    """Load Yawn-Eye images and crop around the detected driver face (with padding).

    Removes car-cabin background shortcuts so the CNN focuses strictly on yawning
    facial geometry and matches the padded face crop sent during live webcam inference.
    """
    from .data_preprocessing import preprocess_yawn_array

    imgs: List[np.ndarray] = []
    ys: List[np.float32] = []
    detected = 0
    for p, y in zip(paths, labels):
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            continue
        face = detector.detect(img)
        if face is not None:
            detected += 1
            fh, fw = img.shape[:2]
            x1, y1, x2, y2 = face.bbox
            bw, bh = x2 - x1, y2 - y1
            px, py = int(bw * 0.35), int(bh * 0.30)
            fx1, fy1 = max(0, x1 - px), max(0, y1 - py)
            fx2, fy2 = min(fw, x2 + px), min(fh, y2 + py)
            crop = img[fy1:fy2, fx1:fx2]
            if crop.size == 0:
                crop = img
        else:
            crop = img
        imgs.append(preprocess_yawn_array(crop, img_size=YAWN_IMG_SIZE, is_bgr=True, normalize=True))
        ys.append(np.float32(y))
    print(f"  Face-cropped {detected}/{len(paths)} yawn images via {detector.backend}.")
    return np.stack(imgs, axis=0), np.array(ys, dtype=np.float32)


def train_yawn_cnn(yawn_info: dict, epochs: int, batch_size: int = 32):
    import tensorflow as tf
    from .face_detection import FaceDetector

    print("\n" + "=" * 68)
    print("Training Model 3: Yawn Detection CNN (Face-Cropped MobileNetV2)")
    print("=" * 68)
    t0 = time.time()

    splits = make_yawn_splits(yawn_info["yawn_records"])
    tr_p, tr_y = splits["train"]
    va_p, va_y = splits["val"]
    te_p, te_y = splits["test"]

    print(f"Yawn splits — Train: {len(tr_p)}, Val: {len(va_p)}, Test: {len(te_p)}")
    detector = FaceDetector(prefer_mediapipe=True, auto_download=False)
    try:
        x_tr, y_tr = _load_face_cropped_yawn_arrays(tr_p, tr_y, detector)
        x_va, y_va = _load_face_cropped_yawn_arrays(va_p, va_y, detector)
        x_te, y_te = _load_face_cropped_yawn_arrays(te_p, te_y, detector)
    finally:
        detector.close()

    train_ds = tf.data.Dataset.from_tensor_slices((x_tr, y_tr)).shuffle(len(x_tr), seed=RANDOM_SEED).batch(batch_size).prefetch(tf.data.AUTOTUNE)
    val_ds = tf.data.Dataset.from_tensor_slices((x_va, y_va)).batch(batch_size).prefetch(tf.data.AUTOTUNE)
    test_ds = tf.data.Dataset.from_tensor_slices((x_te, y_te)).batch(batch_size).prefetch(tf.data.AUTOTUNE)

    model = build_mobilenetv2_yawn_model(input_shape=(YAWN_IMG_SIZE[1], YAWN_IMG_SIZE[0], 3), learning_rate=5e-4, use_augmentation=True)

    # Stage 1: Head training
    head_epochs = max(4, epochs // 2)
    ft_epochs = max(3, epochs - head_epochs)
    print(f"\n[Stage 1] Training Yawn head ({head_epochs} epochs)...")
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=head_epochs, callbacks=_make_callbacks(YAWN_CNN_PATH, patience=3))

    # Stage 2: Fine-tune last 30 backbone layers except BatchNorm
    print(f"\n[Stage 2] Fine-tuning last 30 backbone layers except BatchNorm ({ft_epochs} epochs, lr=2e-5)...")
    model = unfreeze_top_layers(model, "mobilenetv2", unfreeze_last_n=30, fine_tune_lr=2e-5)
    h2 = model.fit(train_ds, validation_data=val_ds, epochs=ft_epochs, callbacks=_make_callbacks(YAWN_CNN_PATH, patience=4))

    elapsed = time.time() - t0

    best_model = tf.keras.models.load_model(str(YAWN_CNN_PATH), compile=False)
    best_model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

    history_dict = _merge_histories(h1.history, h2.history)
    hist_plot = _save_history_and_plot("yawn_cnn", "Yawn Detection CNN (MobileNetV2)", history_dict, elapsed)

    res = evaluate_binary_model(best_model, test_ds, YAWN_CLASS_NAMES, "yawn_cnn", "Yawn CNN", split_name="Yawn-Eye Test Set")
    res["history_plot"] = hist_plot
    res["training_seconds"] = round(elapsed, 1)
    res["train_samples_used"] = int(len(x_tr))
    res["architecture"] = "MobileNetV2 + Face-Cropped ROI"

    # Real Grad-CAM on face-cropped held-out test samples
    gcam_samples = []
    for target in (0, 1):
        idxs = [i for i, lbl in enumerate(y_te) if int(lbl) == target][:3]
        for idx in idxs:
            gcam_samples.append((x_te[idx], target, te_p[idx]))
    gcam_path = PLOTS_DIR / "gradcam_yawn_cnn.png"
    generate_gradcam_gallery(best_model, gcam_samples, YAWN_CLASS_NAMES, "Grad-CAM — Yawn CNN (Face-Cropped Test Set)", gcam_path)
    res["gradcam_plot"] = str(gcam_path.relative_to(PLOTS_DIR.parent.parent))

    save_evaluation_results({"yawn_cnn": res})
    print(f"Yawn CNN saved -> {YAWN_CNN_PATH} | Test Acc: {res['accuracy']*100:.2f}% | F1: {res['f1_score']*100:.2f}%")
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="DriveAware AI training & evaluation CLI")
    parser.add_argument("--model", choices=["all", "custom_cnn", "mobilenetv2", "efficientnetb0", "yawn_cnn"], default="all")
    parser.add_argument("--epochs-custom", type=int, default=8)
    parser.add_argument("--epochs-mobilenet", type=int, default=5)
    parser.add_argument("--finetune-epochs", type=int, default=3)
    parser.add_argument("--epochs-effnet", type=int, default=5)
    parser.add_argument("--epochs-yawn", type=int, default=14)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--max-train-samples", type=int, default=None, help="Optional stratified cap on MRL train set for faster CPU runs")
    parser.add_argument("--max-eval-samples", type=int, default=None, help="Optional stratified cap on MRL val/test set")
    parser.add_argument("--inspect-only", action="store_true", help="Inspect datasets and regenerate summary plots only")
    args = parser.parse_args()

    ensure_directories()

    print("Scanning real datasets...")
    mrl_info = scan_mrl_dataset()
    yawn_info = scan_yawn_dataset()
    if args.inspect_only or not (PLOTS_DIR / "mrl_class_distribution.png").exists():
        summary = generate_dataset_summary_and_plots(mrl_info, yawn_info)
        print(json.dumps(summary, indent=2))
    else:
        print(f"Loaded MRL ({mrl_info.get('total_images', 0):,} imgs) & Yawn ({yawn_info.get('total_images', 0):,} imgs).")

    if args.inspect_only:
        return

    if args.model in ("all", "custom_cnn", "mobilenetv2", "efficientnetb0"):
        if not mrl_info.get("exists"):
            raise FileNotFoundError(
                "MRL Eye Dataset not found under datasets/mrl_eye/. "
                "Please download and extract it first."
            )
        splits = make_leakage_free_mrl_splits(mrl_info["records"], val_ratio=0.15, test_ratio=0.15, seed=RANDOM_SEED)
        print(
            f"\nSubject-disjoint MRL splits created:\n"
            f"  Train: {len(splits['train'][0]):,} imgs across {len(splits['train'][2])} subjects\n"
            f"  Val:   {len(splits['val'][0]):,} imgs across {len(splits['val'][2])} subjects\n"
            f"  Test:  {len(splits['test'][0]):,} imgs across {len(splits['test'][2])} subjects\n"
            f"  (Note: Kaggle pre-split overlap train/test was {mrl_info['presplit_subject_overlap_train_test']} subjects — eliminated!)"
        )
        yawn_eye_records = yawn_info.get("eye_records") if yawn_info.get("exists") else None

        if args.model in ("all", "custom_cnn"):
            train_custom_eye_cnn(splits, args.epochs_custom, args.batch_size, args.max_train_samples, args.max_eval_samples, yawn_eye_records)
        if args.model in ("all", "mobilenetv2"):
            train_mobilenetv2_eye(splits, args.epochs_mobilenet, args.finetune_epochs, args.batch_size, args.max_train_samples, args.max_eval_samples, yawn_eye_records)
        if args.model == "efficientnetb0":
            train_efficientnetb0_eye(splits, args.epochs_effnet, args.batch_size, args.max_train_samples, args.max_eval_samples)

    if args.model in ("all", "yawn_cnn"):
        if not yawn_info.get("exists") or not yawn_info.get("yawn_records"):
            raise FileNotFoundError(
                "Yawn Eye Dataset not found under datasets/yawn_eye/. "
                "Please download and extract it first."
            )
        train_yawn_cnn(yawn_info, epochs=args.epochs_yawn, batch_size=32)

    # Regenerate comparison chart across all real evaluated eye models
    all_results = load_evaluation_results()
    comp_path = PLOTS_DIR / "model_comparison.png"
    if plot_model_comparison(all_results, comp_path):
        print(f"Model comparison plot saved -> {comp_path}")


if __name__ == "__main__":
    main()
