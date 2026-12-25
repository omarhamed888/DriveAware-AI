"""Custom CNN architectures built from scratch using TensorFlow / Keras."""

from __future__ import annotations

from typing import Tuple

import tensorflow as tf
from tensorflow.keras import layers, models, regularizers

from .config import CHANNELS, EYE_IMG_SIZE, YAWN_IMG_SIZE
from .data_preprocessing import build_eye_augmentation_layer, build_yawn_augmentation_layer


def build_custom_eye_cnn(
    input_shape: Tuple[int, int, int] = (EYE_IMG_SIZE[1], EYE_IMG_SIZE[0], CHANNELS),
    learning_rate: float = 1e-3,
    dropout_rate: float = 0.4,
    use_augmentation: bool = True,
) -> tf.keras.Model:
    """Build a compact yet expressive Custom CNN for binary Open/Closed eye classification.

    Architecture:
      - Optional on-GPU/CPU Keras data augmentation (active only during training).
      - 4 convolutional blocks: Conv2D -> BatchNorm -> ReLU -> Conv2D/MaxPool -> Dropout.
      - GlobalAveragePooling2D keeps parameter count low and enables sharp Grad-CAM heatmaps.
      - Dense classification head with Dropout and sigmoid output (P(Open Eye)).
    """
    inputs = layers.Input(shape=input_shape, name="eye_input")
    x = inputs

    if use_augmentation:
        x = build_eye_augmentation_layer()(x)

    # Block 1
    x = layers.Conv2D(32, (3, 3), padding="same", use_bias=False, name="conv1_1")(x)
    x = layers.BatchNormalization(name="bn1_1")(x)
    x = layers.Activation("relu", name="relu1_1")(x)
    x = layers.MaxPooling2D((2, 2), name="pool1")(x)

    # Block 2
    x = layers.Conv2D(64, (3, 3), padding="same", use_bias=False, name="conv2_1")(x)
    x = layers.BatchNormalization(name="bn2_1")(x)
    x = layers.Activation("relu", name="relu2_1")(x)
    x = layers.MaxPooling2D((2, 2), name="pool2")(x)
    x = layers.Dropout(0.15, name="drop2")(x)

    # Block 3
    x = layers.Conv2D(128, (3, 3), padding="same", use_bias=False, name="conv3_1")(x)
    x = layers.BatchNormalization(name="bn3_1")(x)
    x = layers.Activation("relu", name="relu3_1")(x)
    x = layers.Conv2D(128, (3, 3), padding="same", use_bias=False, name="conv3_2")(x)
    x = layers.BatchNormalization(name="bn3_2")(x)
    x = layers.Activation("relu", name="relu3_2")(x)
    x = layers.MaxPooling2D((2, 2), name="pool3")(x)
    x = layers.Dropout(0.25, name="drop3")(x)

    # Block 4 (final spatial feature map used for Grad-CAM)
    x = layers.Conv2D(256, (3, 3), padding="same", use_bias=False, name="last_conv")(x)
    x = layers.BatchNormalization(name="bn4_1")(x)
    x = layers.Activation("relu", name="relu4_1")(x)

    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(128, kernel_regularizer=regularizers.l2(1e-4), use_bias=False, name="fc1")(x)
    x = layers.BatchNormalization(name="bn_fc1")(x)
    x = layers.Activation("relu", name="relu_fc1")(x)
    x = layers.Dropout(dropout_rate, name="drop_fc1")(x)

    outputs = layers.Dense(1, activation="sigmoid", name="eye_state_prob")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="CustomCNN_EyeState")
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


def build_yawn_cnn(
    input_shape: Tuple[int, int, int] = (YAWN_IMG_SIZE[1], YAWN_IMG_SIZE[0], CHANNELS),
    learning_rate: float = 1e-3,
    dropout_rate: float = 0.45,
    use_augmentation: bool = True,
) -> tf.keras.Model:
    """Build a dedicated CNN classifier for binary Yawn vs No-Yawn detection.

    Uses slightly larger input resolution (128x128) and RGB color features to capture
    jaw drop, open mouth cavity, and lip geometry.
    """
    inputs = layers.Input(shape=input_shape, name="yawn_input")
    x = inputs

    if use_augmentation:
        x = build_yawn_augmentation_layer()(x)

    for idx, (filters, drop) in enumerate([(32, 0.10), (64, 0.15), (128, 0.25)], start=1):
        x = layers.Conv2D(filters, (3, 3), padding="same", use_bias=False, name=f"yawn_conv{idx}")(x)
        x = layers.BatchNormalization(name=f"yawn_bn{idx}")(x)
        x = layers.Activation("relu", name=f"yawn_relu{idx}")(x)
        x = layers.MaxPooling2D((2, 2), name=f"yawn_pool{idx}")(x)
        x = layers.Dropout(drop, name=f"yawn_drop{idx}")(x)

    x = layers.Conv2D(256, (3, 3), padding="same", use_bias=False, name="last_conv")(x)
    x = layers.BatchNormalization(name="yawn_bn4")(x)
    x = layers.Activation("relu", name="yawn_relu4")(x)
    x = layers.MaxPooling2D((2, 2), name="yawn_pool4")(x)

    x = layers.GlobalAveragePooling2D(name="yawn_gap")(x)
    x = layers.Dense(128, kernel_regularizer=regularizers.l2(1e-4), use_bias=False, name="yawn_fc1")(x)
    x = layers.BatchNormalization(name="yawn_bn_fc1")(x)
    x = layers.Activation("relu", name="yawn_relu_fc1")(x)
    x = layers.Dropout(dropout_rate, name="yawn_drop_fc1")(x)

    outputs = layers.Dense(1, activation="sigmoid", name="yawn_prob")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="CustomCNN_Yawn")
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
