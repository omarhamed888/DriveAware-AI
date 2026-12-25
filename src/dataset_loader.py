"""Dataset inspection, leakage-free splitting, visualization, and tf.data pipelines.

Handles the exact real folder structures of:
  1. MRL Eye Dataset (`akashshingha850/mrl-eye-dataset`):
       datasets/mrl_eye/data/{train,val,test}/{awake,sleepy}/*.png
       (also handles flat Open/Closed or sXXXX folders if a different mirror is used)
     IMPORTANT LEAKAGE PREVENTION:
       MRL filenames encode the subject ID (e.g. `s0001_01846_0_0_1_0_0_01.png`).
       If you blindly use the pre-split train/val/test folders, the same person appears
       in both training and test sets! This module detects subject IDs and performs
       a **subject-disjoint GroupShuffleSplit** so unseen drivers are strictly held out
       for validation and testing (and reports the pre-split overlap transparently).

  2. Yawn Eye Dataset (`serenaraju/yawn-eye-dataset-new`):
       datasets/yawn_eye/dataset_new/{train,test}/{Open,Closed,yawn,no_yawn}/*.jpg
       (auto-discovers nested folder names case-insensitively)
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from .config import (
    BATCH_SIZE,
    DATASET_SUMMARY_PATH,
    EYE_IMG_SIZE,
    IMAGE_EXTENSIONS,
    MRL_DATASET_DIR,
    PLOTS_DIR,
    RANDOM_SEED,
    YAWN_DATASET_DIR,
    YAWN_IMG_SIZE,
)
from .data_preprocessing import preprocess_eye_array, preprocess_yawn_array
from .evaluation import BG_DARK, BLUE, CYAN, EMERALD, PANEL_DARK, TEXT_LIGHT, TEXT_MUTED, _apply_dark_style

SUBJECT_REGEX = re.compile(r"^(s\d+)_", re.IGNORECASE)

MRL_CLASS_MAP = {
    "sleepy": 0,
    "closed": 0,
    "closed_eyes": 0,
    "awake": 1,
    "open": 1,
    "open_eyes": 1,
}

YAWN_CLASS_MAP = {
    "no_yawn": 0,
    "noyawn": 0,
    "no yawn": 0,
    "yawn": 1,
}

YAWN_EYE_CLASS_MAP = {
    "closed": 0,
    "closed_eyes": 0,
    "open": 1,
    "open_eyes": 1,
}


def _iter_images(directory: Path) -> List[Path]:
    if not directory.exists():
        return []
    return [p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]


def extract_subject_id(filepath: Path) -> str:
    """Extract MRL subject ID (e.g., 's0001') from filename; falls back to filename stem."""
    match = SUBJECT_REGEX.match(filepath.name)
    if match:
        return match.group(1).lower()
    return filepath.stem


def parse_mrl_metadata(filepath: Path) -> Dict[str, Optional[int]]:
    """Parse MRL Eye filename attributes if following the standard 8-field convention:
    subject_image_gender_glasses_eyeState_reflections_lighting_sensor.png
    """
    parts = filepath.stem.split("_")
    if len(parts) >= 8 and parts[0].lower().startswith("s"):
        try:
            return {
                "gender": int(parts[2]),
                "glasses": int(parts[3]),
                "eye_state": int(parts[4]),
                "reflections": int(parts[5]),
                "lighting": int(parts[6]),
                "sensor": int(parts[7]),
            }
        except ValueError:
            pass
    return {}


def scan_mrl_dataset(root_dir: Path = MRL_DATASET_DIR) -> Dict[str, object]:
    """Scan MRL Eye Dataset and return real file paths, labels, subjects, and split stats."""
    records: List[Tuple[str, int, str, str]] = []  # (path, label, subject_id, orig_split)
    raw_split_counts: Dict[str, Dict[str, int]] = defaultdict(lambda: {"Closed": 0, "Open": 0})
    subjects_by_orig_split: Dict[str, set] = defaultdict(set)
    glasses_counts: Counter = Counter()
    lighting_counts: Counter = Counter()

    if not root_dir.exists():
        return {"exists": False, "records": [], "total_images": 0}

    for img_path in _iter_images(root_dir):
        folder_name = img_path.parent.name.lower()
        if folder_name not in MRL_CLASS_MAP:
            continue
        label = MRL_CLASS_MAP[folder_name]
        label_name = "Open" if label == 1 else "Closed"
        subj = extract_subject_id(img_path)

        # Detect original split directory if present
        parts_lower = [p.lower() for p in img_path.parts]
        orig_split = "all"
        for sp in ("train", "val", "validation", "test"):
            if sp in parts_lower:
                orig_split = "val" if sp == "validation" else sp
                break

        records.append((str(img_path), label, subj, orig_split))
        raw_split_counts[orig_split][label_name] += 1
        subjects_by_orig_split[orig_split].add(subj)

        meta = parse_mrl_metadata(img_path)
        if meta:
            glasses_counts["With Glasses" if meta["glasses"] == 1 else "No Glasses"] += 1
            lighting_counts["Good Lighting" if meta["lighting"] == 1 else "Low Lighting"] += 1

    # Measure potential subject leakage in pre-split folders
    train_subjs = subjects_by_orig_split.get("train", set())
    val_subjs = subjects_by_orig_split.get("val", set())
    test_subjs = subjects_by_orig_split.get("test", set())
    overlap_train_test = len(train_subjs & test_subjs)
    overlap_train_val = len(train_subjs & val_subjs)

    total_closed = sum(1 for r in records if r[1] == 0)
    total_open = sum(1 for r in records if r[1] == 1)
    all_subjects = sorted({r[2] for r in records})

    return {
        "exists": len(records) > 0,
        "root_dir": str(root_dir),
        "total_images": len(records),
        "class_counts": {"Closed": total_closed, "Open": total_open},
        "unique_subjects": len(all_subjects),
        "raw_split_counts": dict(raw_split_counts),
        "presplit_subject_overlap_train_test": overlap_train_test,
        "presplit_subject_overlap_train_val": overlap_train_val,
        "glasses_distribution": dict(glasses_counts),
        "lighting_distribution": dict(lighting_counts),
        "records": records,
    }


def scan_yawn_dataset(root_dir: Path = YAWN_DATASET_DIR) -> Dict[str, object]:
    """Scan Yawn Eye Dataset and return real counts & paths for all 4 folders."""
    yawn_records: List[Tuple[str, int, str]] = []  # (path, label, orig_split)
    eye_records: List[Tuple[str, int, str]] = []
    split_counts: Dict[str, Dict[str, int]] = defaultdict(lambda: {"Open": 0, "Closed": 0, "yawn": 0, "no_yawn": 0})

    if not root_dir.exists():
        return {"exists": False, "yawn_records": [], "eye_records": [], "total_images": 0}

    for img_path in _iter_images(root_dir):
        folder_name = img_path.parent.name.lower()
        parts_lower = [p.lower() for p in img_path.parts]
        orig_split = "all"
        for sp in ("train", "val", "validation", "test"):
            if sp in parts_lower:
                orig_split = "val" if sp == "validation" else sp
                break

        if folder_name in YAWN_CLASS_MAP:
            label = YAWN_CLASS_MAP[folder_name]
            yawn_records.append((str(img_path), label, orig_split))
            key = "yawn" if label == 1 else "no_yawn"
            split_counts[orig_split][key] += 1
        elif folder_name in YAWN_EYE_CLASS_MAP:
            label = YAWN_EYE_CLASS_MAP[folder_name]
            eye_records.append((str(img_path), label, orig_split))
            key = "Open" if label == 1 else "Closed"
            split_counts[orig_split][key] += 1

    all_counts = {
        "Open": sum(v["Open"] for v in split_counts.values()),
        "Closed": sum(v["Closed"] for v in split_counts.values()),
        "yawn": sum(v["yawn"] for v in split_counts.values()),
        "no_yawn": sum(v["no_yawn"] for v in split_counts.values()),
    }

    return {
        "exists": (len(yawn_records) + len(eye_records)) > 0,
        "root_dir": str(root_dir),
        "total_images": len(yawn_records) + len(eye_records),
        "class_counts": all_counts,
        "raw_split_counts": dict(split_counts),
        "yawn_records": yawn_records,
        "eye_records": eye_records,
    }


def make_leakage_free_mrl_splits(
    records: List[Tuple[str, int, str, str]],
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = RANDOM_SEED,
) -> Dict[str, Tuple[List[str], List[int], List[str]]]:
    """Split MRL records by subject ID (zero driver overlap across train/val/test)."""
    paths = np.array([r[0] for r in records])
    labels = np.array([r[1] for r in records], dtype=np.int32)
    groups = np.array([r[2] for r in records])

    unique_groups = np.unique(groups)
    if len(unique_groups) < 5:
        # Fallback if non-standard filenames without subject prefixes
        p_tr, p_tmp, y_tr, y_tmp, g_tr, g_tmp = train_test_split(
            paths, labels, groups, test_size=val_ratio + test_ratio, stratify=labels, random_state=seed
        )
        rel_test = test_ratio / (val_ratio + test_ratio)
        p_va, p_te, y_va, y_te, g_va, g_te = train_test_split(
            p_tmp, y_tmp, g_tmp, test_size=rel_test, stratify=y_tmp, random_state=seed
        )
    else:
        gss1 = GroupShuffleSplit(n_splits=1, test_size=val_ratio + test_ratio, random_state=seed)
        train_idx, tmp_idx = next(gss1.split(paths, labels, groups))
        p_tr, y_tr, g_tr = paths[train_idx], labels[train_idx], groups[train_idx]
        p_tmp, y_tmp, g_tmp = paths[tmp_idx], labels[tmp_idx], groups[tmp_idx]

        rel_test = test_ratio / (val_ratio + test_ratio)
        gss2 = GroupShuffleSplit(n_splits=1, test_size=rel_test, random_state=seed + 1)
        val_rel_idx, test_rel_idx = next(gss2.split(p_tmp, y_tmp, g_tmp))
        p_va, y_va, g_va = p_tmp[val_rel_idx], y_tmp[val_rel_idx], g_tmp[val_rel_idx]
        p_te, y_te, g_te = p_tmp[test_rel_idx], y_tmp[test_rel_idx], g_tmp[test_rel_idx]

    return {
        "train": (p_tr.tolist(), y_tr.tolist(), sorted(set(g_tr.tolist()))),
        "val": (p_va.tolist(), y_va.tolist(), sorted(set(g_va.tolist()))),
        "test": (p_te.tolist(), y_te.tolist(), sorted(set(g_te.tolist()))),
    }


def make_yawn_splits(
    yawn_records: List[Tuple[str, int, str]],
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = RANDOM_SEED,
) -> Dict[str, Tuple[List[str], List[int]]]:
    """Create stratified train/val/test splits for the Yawn vs No-Yawn classifier.

    Preserves the dataset's existing `test` folder strictly as the held-out test set
    if it exists, splitting `train` into train/val with stratification.
    """
    train_pool = [(p, y) for p, y, sp in yawn_records if sp != "test"]
    test_pool = [(p, y) for p, y, sp in yawn_records if sp == "test"]

    if test_pool and len(train_pool) >= 20:
        p_tr_all = [x[0] for x in train_pool]
        y_tr_all = [x[1] for x in train_pool]
        p_tr, p_va, y_tr, y_va = train_test_split(
            p_tr_all, y_tr_all, test_size=val_ratio / (1.0 - test_ratio), stratify=y_tr_all, random_state=seed
        )
        p_te = [x[0] for x in test_pool]
        y_te = [x[1] for x in test_pool]
    else:
        p_all = [r[0] for r in yawn_records]
        y_all = [r[1] for r in yawn_records]
        p_tr, p_tmp, y_tr, y_tmp = train_test_split(
            p_all, y_all, test_size=val_ratio + test_ratio, stratify=y_all, random_state=seed
        )
        rel_test = test_ratio / (val_ratio + test_ratio)
        p_va, p_te, y_va, y_te = train_test_split(
            p_tmp, y_tmp, test_size=rel_test, stratify=y_tmp, random_state=seed
        )

    return {
        "train": (p_tr, y_tr),
        "val": (p_va, y_va),
        "test": (p_te, y_te),
    }


def _subsample_stratified(
    paths: List[str],
    labels: List[int],
    max_samples: Optional[int],
    seed: int = RANDOM_SEED,
) -> Tuple[List[str], List[int]]:
    if not max_samples or len(paths) <= max_samples:
        return paths, labels
    p_sub, _, y_sub, _ = train_test_split(
        paths, labels, train_size=max_samples, stratify=labels, random_state=seed
    )
    return list(p_sub), list(y_sub)


def build_eye_tf_dataset(
    paths: List[str],
    labels: List[int],
    img_size: Tuple[int, int] = EYE_IMG_SIZE,
    batch_size: int = BATCH_SIZE,
    shuffle: bool = False,
    apply_clahe: bool = True,
    max_samples: Optional[int] = None,
    seed: int = RANDOM_SEED,
    cache: bool = True,
):
    """Build a fast TensorFlow dataset with IR-to-RGB CLAHE preprocessing."""
    import tensorflow as tf

    if max_samples:
        paths, labels = _subsample_stratified(paths, labels, max_samples, seed=seed)

    def _py_load(path_bytes):
        path_str = path_bytes.numpy().decode("utf-8")
        img = cv2.imread(path_str, cv2.IMREAD_UNCHANGED)
        if img is None:
            return np.zeros((img_size[1], img_size[0], 3), dtype=np.float32)
        return preprocess_eye_array(img, img_size=img_size, apply_clahe=apply_clahe, is_bgr=True, normalize=True)

    def _map_fn(p, y):
        img = tf.py_function(func=_py_load, inp=[p], Tout=tf.float32)
        img.set_shape((img_size[1], img_size[0], 3))
        return img, tf.cast(y, tf.float32)

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    ds = ds.map(_map_fn, num_parallel_calls=tf.data.AUTOTUNE)
    if cache and len(paths) <= 30000:
        ds = ds.cache()
    if shuffle:
        ds = ds.shuffle(buffer_size=min(len(paths), 8192), seed=seed, reshuffle_each_iteration=True)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds


def build_yawn_tf_dataset(
    paths: List[str],
    labels: List[int],
    img_size: Tuple[int, int] = YAWN_IMG_SIZE,
    batch_size: int = 32,
    shuffle: bool = False,
    seed: int = RANDOM_SEED,
    cache: bool = True,
):
    """Build a TensorFlow dataset for Yawn vs No-Yawn classification."""
    import tensorflow as tf

    def _py_load(path_bytes):
        path_str = path_bytes.numpy().decode("utf-8")
        img = cv2.imread(path_str, cv2.IMREAD_UNCHANGED)
        if img is None:
            return np.zeros((img_size[1], img_size[0], 3), dtype=np.float32)
        return preprocess_yawn_array(img, img_size=img_size, is_bgr=True, normalize=True)

    def _map_fn(p, y):
        img = tf.py_function(func=_py_load, inp=[p], Tout=tf.float32)
        img.set_shape((img_size[1], img_size[0], 3))
        return img, tf.cast(y, tf.float32)

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    ds = ds.map(_map_fn, num_parallel_calls=tf.data.AUTOTUNE)
    if cache and len(paths) <= 10000:
        ds = ds.cache()
    if shuffle:
        ds = ds.shuffle(buffer_size=min(len(paths), 4096), seed=seed, reshuffle_each_iteration=True)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds


def generate_dataset_summary_and_plots(
    mrl_info: Optional[Dict[str, object]] = None,
    yawn_info: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """Save real dataset statistics JSON and dark-themed distribution/sample plots."""
    if mrl_info is None:
        mrl_info = scan_mrl_dataset()
    if yawn_info is None:
        yawn_info = scan_yawn_dataset()

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, object] = {"mrl_eye": {}, "yawn_eye": {}}

    if mrl_info.get("exists"):
        summary["mrl_eye"] = {
            k: v for k, v in mrl_info.items() if k != "records"
        }
        _plot_mrl_distribution(summary["mrl_eye"], PLOTS_DIR / "mrl_class_distribution.png")
        _plot_sample_grid(
            mrl_info["records"],
            classes=[(0, "Closed (Sleepy)"), (1, "Open (Awake)")],
            title="MRL Eye Dataset — Real Samples (Left: Raw IR, Right: CLAHE-Aligned)",
            output_path=PLOTS_DIR / "mrl_samples.png",
            is_eye=True,
        )

    if yawn_info.get("exists"):
        summary["yawn_eye"] = {
            k: v for k, v in yawn_info.items() if k not in ("yawn_records", "eye_records")
        }
        _plot_yawn_distribution(summary["yawn_eye"], PLOTS_DIR / "yawn_class_distribution.png")
        combined = []
        for p, y, _ in yawn_info["yawn_records"]:
            combined.append((p, y, "yawn" if y == 1 else "no_yawn"))
        for p, y, _ in yawn_info["eye_records"]:
            combined.append((p, y + 2, "Open" if y == 1 else "Closed"))
        _plot_yawn_sample_grid(combined, PLOTS_DIR / "yawn_samples.png")

    DATASET_SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    DATASET_SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _plot_mrl_distribution(mrl_summary: dict, output_path: Path) -> None:
    _apply_dark_style()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=140)

    cc = mrl_summary.get("class_counts", {})
    labels = list(cc.keys())
    vals = [cc[k] for k in labels]
    bars = axes[0].bar(labels, vals, color=[BLUE, CYAN], edgecolor=BG_DARK, width=0.52)
    for b, v in zip(bars, vals):
        axes[0].text(b.get_x() + b.get_width() / 2.0, v + max(vals) * 0.02, f"{v:,}", ha="center", fontweight="bold", color=TEXT_LIGHT)
    axes[0].set_title("MRL Eye Dataset — Class Distribution", fontweight="bold", pad=10)
    axes[0].set_ylabel("Number of Images")
    axes[0].set_ylim(0, max(vals) * 1.15 if vals else 10)
    axes[0].grid(True, axis="y", alpha=0.5)

    # Glasses / Lighting attribute chart if metadata parsed
    gd = mrl_summary.get("glasses_distribution", {})
    ld = mrl_summary.get("lighting_distribution", {})
    if gd or ld:
        cats = list(gd.keys()) + list(ld.keys())
        cvals = list(gd.values()) + list(ld.values())
        colors = [CYAN] * len(gd) + [EMERALD] * len(ld)
        bars2 = axes[1].barh(cats, cvals, color=colors, edgecolor=BG_DARK)
        for b, v in zip(bars2, cvals):
            axes[1].text(v + max(cvals) * 0.015, b.get_y() + b.get_height() / 2.0, f"{v:,}", va="center", fontsize=9, color=TEXT_LIGHT)
        axes[1].set_title("Condition Breakdown (Filename Metadata)", fontweight="bold", pad=10)
        axes[1].set_xlabel("Number of Images")
        axes[1].set_xlim(0, max(cvals) * 1.2)
        axes[1].grid(True, axis="x", alpha=0.5)
    else:
        axes[1].axis("off")

    plt.tight_layout()
    fig.savefig(output_path, facecolor=BG_DARK, bbox_inches="tight")
    plt.close(fig)


def _plot_yawn_distribution(yawn_summary: dict, output_path: Path) -> None:
    _apply_dark_style()
    cc = yawn_summary.get("class_counts", {})
    labels = ["Open", "Closed", "no_yawn", "yawn"]
    display = ["Open Eyes", "Closed Eyes", "No Yawn", "Yawn"]
    vals = [cc.get(k, 0) for k in labels]
    fig, ax = plt.subplots(figsize=(7.6, 4.2), dpi=140)
    bars = ax.bar(display, vals, color=[CYAN, BLUE, EMERALD, "#F59E0B"], edgecolor=BG_DARK, width=0.55)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2.0, v + max(vals, default=1) * 0.025, f"{v:,}", ha="center", fontweight="bold", color=TEXT_LIGHT)
    ax.set_title("Yawn Eye Dataset — Class Distribution", fontweight="bold", pad=10)
    ax.set_ylabel("Number of Images")
    ax.set_ylim(0, max(vals, default=10) * 1.18)
    ax.grid(True, axis="y", alpha=0.5)
    plt.tight_layout()
    fig.savefig(output_path, facecolor=BG_DARK, bbox_inches="tight")
    plt.close(fig)


def _plot_sample_grid(records, classes, title: str, output_path: Path, is_eye: bool = True) -> None:
    _apply_dark_style()
    rng = np.random.default_rng(RANDOM_SEED)
    fig, axes = plt.subplots(len(classes), 6, figsize=(11.2, 2.2 * len(classes)), dpi=130)
    if len(classes) == 1:
        axes = np.array([axes])

    for row, (cls_idx, cls_name) in enumerate(classes):
        candidates = [r[0] for r in records if r[1] == cls_idx]
        if not candidates:
            continue
        chosen = rng.choice(candidates, size=min(3, len(candidates)), replace=False)
        for j, p in enumerate(chosen):
            img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
            if img is None:
                continue
            raw_disp = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.ndim == 3 else img
            proc_disp = preprocess_eye_array(img, img_size=EYE_IMG_SIZE, apply_clahe=True, is_bgr=True, normalize=True)

            axes[row, j * 2].imshow(raw_disp, cmap="gray" if img.ndim == 2 else None)
            axes[row, j * 2].set_title(f"{cls_name} (Raw)", fontsize=8.5, color=TEXT_MUTED)
            axes[row, j * 2].axis("off")

            axes[row, j * 2 + 1].imshow(proc_disp)
            axes[row, j * 2 + 1].set_title(f"{cls_name} (CLAHE)", fontsize=8.5, color=CYAN)
            axes[row, j * 2 + 1].axis("off")

    fig.suptitle(title, fontsize=12, fontweight="bold", color=TEXT_LIGHT, y=1.02)
    plt.tight_layout()
    fig.savefig(output_path, facecolor=BG_DARK, bbox_inches="tight")
    plt.close(fig)


def _plot_yawn_sample_grid(records, output_path: Path) -> None:
    _apply_dark_style()
    rng = np.random.default_rng(RANDOM_SEED)
    class_order = [("Open", "Open Eyes"), ("Closed", "Closed Eyes"), ("no_yawn", "No Yawn"), ("yawn", "Yawn")]
    fig, axes = plt.subplots(1, 8, figsize=(13.6, 2.3), dpi=130)
    col = 0
    for key, label in class_order:
        candidates = [r[0] for r in records if r[2] == key]
        chosen = rng.choice(candidates, size=min(2, len(candidates)), replace=False) if candidates else []
        for p in chosen:
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if img is not None:
                axes[col].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            axes[col].set_title(label, fontsize=9, fontweight="bold", color=TEXT_LIGHT)
            axes[col].axis("off")
            col += 1
    while col < 8:
        axes[col].axis("off")
        col += 1
    fig.suptitle("Yawn Eye Dataset — Sample Images", fontsize=12, fontweight="bold", color=TEXT_LIGHT, y=1.05)
    plt.tight_layout()
    fig.savefig(output_path, facecolor=BG_DARK, bbox_inches="tight")
    plt.close(fig)


def load_dataset_summary(path: Path = DATASET_SUMMARY_PATH) -> Dict[str, object]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
