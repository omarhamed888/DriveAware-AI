"""Transfer learning models (MobileNetV2 & optional EfficientNetB0) for eye-state classification."""

from __future__ import annotations

from typing import Tuple

import tensorflow as tf
from tensorflow.keras import layers, models, regularizers

from .config import CHANNELS, EYE_IMG_SIZE
from .data_preprocessing import build_eye_augmentation_layer


def _compile_binary_model(model: tf.keras.Model, learning_rate: float) -> tf.keras.Model:
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.AUC(name="auc"),
        ],
    )
    return model


def build_mobilenetv2_eye_model(
    input_shape: Tuple[int, int, int] = (EYE_IMG_SIZE[1], EYE_IMG_SIZE[0], CHANNELS),
    learning_rate: float = 5e-4,
    dropout_rate: float = 0.35,
    base_trainable: bool = False,
    use_augmentation: bool = True,
) -> tf.keras.Model:
    """Build MobileNetV2 (ImageNet pretrained) for binary Open/Closed eye classification.

    Inputs are expected in [0, 1] float32 and are internally rescaled to [-1, 1]
    to match MobileNetV2's ImageNet preprocessing expectation.
    """
    inputs = layers.Input(shape=input_shape, name="eye_input")
    x = inputs
    if use_augmentation:
        x = build_eye_augmentation_layer()(x)

    # Convert [0, 1] -> [-1, 1] for MobileNetV2
    x = layers.Rescaling(scale=2.0, offset=-1.0, name="mobilenet_rescale")(x)

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = base_trainable

    x = base_model(x, training=base_trainable)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.BatchNormalization(name="bn_head")(x)
    x = layers.Dropout(dropout_rate, name="drop_head1")(x)
    x = layers.Dense(128, activation="relu", kernel_regularizer=regularizers.l2(1e-4), name="fc_head")(x)
    x = layers.Dropout(dropout_rate * 0.7, name="drop_head2")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="eye_state_prob")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="MobileNetV2_EyeState")
    return _compile_binary_model(model, learning_rate=learning_rate)


def unfreeze_top_layers(
    model: tf.keras.Model,
    backbone_name_substring: str = "mobilenetv2",
    unfreeze_last_n: int = 30,
    fine_tune_lr: float = 1e-5,
) -> tf.keras.Model:
    """Unfreeze the top N non-BatchNorm layers of the transfer-learning backbone for fine-tuning."""
    backbone = None
    for layer in model.layers:
        if backbone_name_substring.lower() in layer.name.lower() and isinstance(layer, tf.keras.Model):
            backbone = layer
            break

    if backbone is None:
        raise ValueError(f"Could not find backbone matching '{backbone_name_substring}' in model layers.")

    backbone.trainable = True
    cutoff = max(0, len(backbone.layers) - unfreeze_last_n)
    for idx, layer in enumerate(backbone.layers):
        if idx < cutoff or isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
        else:
            layer.trainable = True

    return _compile_binary_model(model, learning_rate=fine_tune_lr)


def build_efficientnetb0_eye_model(
    input_shape: Tuple[int, int, int] = (EYE_IMG_SIZE[1], EYE_IMG_SIZE[0], CHANNELS),
    learning_rate: float = 5e-4,
    dropout_rate: float = 0.35,
    base_trainable: bool = False,
    use_augmentation: bool = True,
) -> tf.keras.Model:
    """Optional EfficientNetB0 transfer-learning model for additional benchmarking."""
    inputs = layers.Input(shape=input_shape, name="eye_input")
    x = inputs
    if use_augmentation:
        x = build_eye_augmentation_layer()(x)

    # EfficientNetB0 in Keras includes its own Rescaling expecting [0, 255]
    x = layers.Rescaling(scale=255.0, offset=0.0, name="effnet_rescale")(x)

    base_model = tf.keras.applications.EfficientNetB0(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = base_trainable

    x = base_model(x, training=base_trainable)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.BatchNormalization(name="bn_head")(x)
    x = layers.Dropout(dropout_rate, name="drop_head1")(x)
    x = layers.Dense(128, activation="relu", kernel_regularizer=regularizers.l2(1e-4), name="fc_head")(x)
    x = layers.Dropout(dropout_rate * 0.7, name="drop_head2")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="eye_state_prob")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="EfficientNetB0_EyeState")
    return _compile_binary_model(model, learning_rate=learning_rate)


def build_mobilenetv2_yawn_model(
    input_shape: Tuple[int, int, int] = (128, 128, CHANNELS),
    learning_rate: float = 5e-4,
    dropout_rate: float = 0.4,
    use_augmentation: bool = True,
) -> tf.keras.Model:
    """Build MobileNetV2 transfer-learning model for Yawn vs No-Yawn classification.

    Much stronger than training from scratch on the ~1,000-image Yawn dataset.
    """
    from .data_preprocessing import build_yawn_augmentation_layer

    inputs = layers.Input(shape=input_shape, name="yawn_input")
    x = inputs
    if use_augmentation:
        x = build_yawn_augmentation_layer()(x)
    x = layers.Rescaling(scale=2.0, offset=-1.0, name="mobilenet_rescale")(x)

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(dropout_rate, name="drop_head1")(x)
    x = layers.Dense(128, activation="relu", kernel_regularizer=regularizers.l2(1e-4), name="fc_head")(x)
    x = layers.Dropout(dropout_rate * 0.7, name="drop_head2")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="yawn_prob")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="MobileNetV2_Yawn")
    return _compile_binary_model(model, learning_rate=learning_rate)
