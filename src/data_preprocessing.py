"""Image preprocessing & domain adaptation utilities for DriveAware AI.

Key Domain Adaptation Note (IR MRL Eye Dataset -> RGB Webcam Inference):
----------------------------------------------------------------------
The MRL Eye Dataset consists primarily of near-infrared (IR) grayscale eye crops,
while webcam and uploaded driver videos are RGB images under varying ambient light.
To reduce the domain gap without discarding real signal:
  1. Convert eye crops (from both dataset and webcam) to single-channel luminance.
  2. Apply gentle CLAHE (Contrast Limited Adaptive Histogram Equalization) to
     normalize local lighting across IR reflections, shadows, and glasses glare.
  3. Stack the equalized luminance channel into 3 channels (H, W, 3) so both the
     Custom CNN and ImageNet-pretrained backbones (MobileNetV2 / EfficientNetB0)
     receive an aligned representation.
  4. Scale pixel intensities consistently to [0, 1] float32 (or let Keras backbone
     preprocessing layers scale appropriately).
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import cv2
import numpy as np

from .config import EYE_IMG_SIZE, YAWN_IMG_SIZE


def _create_clahe(clip_limit: float = 2.0, tile_grid_size: Tuple[int, int] = (4, 4)) -> cv2.CLAHE:
    return cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)


def preprocess_eye_array(
    image: np.ndarray,
    img_size: Tuple[int, int] = EYE_IMG_SIZE,
    apply_clahe: bool = True,
    is_bgr: bool = True,
    normalize: bool = True,
) -> np.ndarray:
    """Preprocess an eye ROI into an IR/RGB-aligned 3-channel array.

    Args:
        image: Input HxW grayscale or HxWx3 image (uint8).
        img_size: Target (width, height).
        apply_clahe: Apply local contrast equalization to reduce IR vs RGB lighting shift.
        is_bgr: Set True for OpenCV BGR images, False for RGB images.
        normalize: If True, return float32 in [0.0, 1.0]. Otherwise return uint8 [0, 255].

    Returns:
        Array of shape (height, width, 3).
    """
    if image is None or image.size == 0:
        raise ValueError("Cannot preprocess an empty eye image.")

    if image.ndim == 3:
        if image.shape[2] == 4:
            gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY if is_bgr else cv2.COLOR_RGBA2GRAY)
        elif image.shape[2] == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY if is_bgr else cv2.COLOR_RGB2GRAY)
        else:
            gray = image[:, :, 0]
    else:
        gray = image

    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)

    resized = cv2.resize(gray, img_size, interpolation=cv2.INTER_AREA)

    if apply_clahe:
        clahe = _create_clahe(clip_limit=2.0, tile_grid_size=(4, 4))
        resized = clahe.apply(resized)

    # Replicate one luminance channel for three-channel network inputs.
    rgb_aligned = cv2.merge([resized, resized, resized])

    if normalize:
        return (rgb_aligned.astype(np.float32) / 255.0)
    return rgb_aligned


def preprocess_yawn_array(
    image: np.ndarray,
    img_size: Tuple[int, int] = YAWN_IMG_SIZE,
    is_bgr: bool = True,
    normalize: bool = True,
) -> np.ndarray:
    """Preprocess a padded face or fallback mouth crop for the yawning CNN classifier.

    Preserves color cues (lips, inner mouth cavity darkness, teeth) while normalizing
    brightness via YCrCb luminance equalization for robustness across car lighting.
    """
    if image is None or image.size == 0:
        raise ValueError("Cannot preprocess an empty yawn/mouth image.")

    if image.ndim == 2:
        rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.shape[2] == 4:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB if is_bgr else cv2.COLOR_RGBA2RGB)
    else:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if is_bgr else image.copy()

    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)

    resized = cv2.resize(rgb, img_size, interpolation=cv2.INTER_AREA)

    # Gentle luminance equalization in YCrCb keeps lip/mouth color natural
    ycrcb = cv2.cvtColor(resized, cv2.COLOR_RGB2YCrCb)
    clahe = _create_clahe(clip_limit=1.5, tile_grid_size=(4, 4))
    ycrcb[:, :, 0] = clahe.apply(ycrcb[:, :, 0])
    rgb = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB)

    if normalize:
        return (rgb.astype(np.float32) / 255.0)
    return rgb


def load_and_preprocess_eye_file(
    path: str | Path,
    img_size: Tuple[int, int] = EYE_IMG_SIZE,
    apply_clahe: bool = True,
) -> np.ndarray:
    """Load an eye image from disk and return float32 [0, 1] array (H, W, 3)."""
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Failed to read image: {path}")
    return preprocess_eye_array(img, img_size=img_size, apply_clahe=apply_clahe, is_bgr=True, normalize=True)


def load_and_preprocess_yawn_file(
    path: str | Path,
    img_size: Tuple[int, int] = YAWN_IMG_SIZE,
) -> np.ndarray:
    """Load a yawn/mouth image from disk and return float32 [0, 1] array (H, W, 3)."""
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Failed to read image: {path}")
    return preprocess_yawn_array(img, img_size=img_size, is_bgr=True, normalize=True)


def build_eye_augmentation_layer(seed: int = 42):
    """Keras data augmentation block tailored for eye crops (preserves Open/Closed cues)."""
    import tensorflow as tf

    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal", seed=seed),
            tf.keras.layers.RandomRotation(0.06, fill_mode="nearest", seed=seed),
            tf.keras.layers.RandomTranslation(0.06, 0.06, fill_mode="nearest", seed=seed),
            tf.keras.layers.RandomZoom((-0.08, 0.12), fill_mode="nearest", seed=seed),
            tf.keras.layers.RandomContrast(0.20, seed=seed),
            tf.keras.layers.RandomBrightness(0.15, value_range=(0.0, 1.0), seed=seed),
        ],
        name="eye_augmentation",
    )


def build_yawn_augmentation_layer(seed: int = 42):
    """Keras data augmentation block for mouth / yawning images."""
    import tensorflow as tf

    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal", seed=seed),
            tf.keras.layers.RandomRotation(0.08, fill_mode="nearest", seed=seed),
            tf.keras.layers.RandomTranslation(0.07, 0.07, fill_mode="nearest", seed=seed),
            tf.keras.layers.RandomZoom((-0.10, 0.12), fill_mode="nearest", seed=seed),
            tf.keras.layers.RandomContrast(0.18, seed=seed),
            tf.keras.layers.RandomBrightness(0.15, value_range=(0.0, 1.0), seed=seed),
        ],
        name="yawn_augmentation",
    )
