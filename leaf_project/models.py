"""Serializable Keras models for the three COMP 263 experiments.

All classifiers accept RGB float32 pixels in [0, 255]. Preprocessing is part
of the saved model. No labels are used to build or train the autoencoder.
References: https://keras.io/api/applications/mobilenet/mobilenet_models/
and https://keras.io/guides/transfer_learning/ .
"""
from __future__ import annotations

from typing import Sequence

import tensorflow as tf

keras = tf.keras
layers = keras.layers


DEFAULT_CNN_VARIANTS = [
    {"name": "baseline", "filters": [32, 64], "dropout": 0.0,
     "batch_norm": False, "optimizer": "adam"},
    {"name": "deeper", "filters": [32, 64, 128], "dropout": 0.0,
     "batch_norm": False, "optimizer": "adam"},
    {"name": "wider", "filters": [64, 128], "dropout": 0.0,
     "batch_norm": False, "optimizer": "adam"},
    {"name": "dropout", "filters": [32, 64], "dropout": 0.4,
     "batch_norm": False, "optimizer": "adam"},
    {"name": "batch_norm", "filters": [32, 64], "dropout": 0.0,
     "batch_norm": True, "optimizer": "adam"},
    {"name": "sgd", "filters": [32, 64], "dropout": 0.0,
     "batch_norm": False, "optimizer": "sgd"},
]


def _check_shape(image_size: int, filters: Sequence[int]) -> None:
    if image_size < 32 or image_size % (2 ** len(filters)):
        raise ValueError("image_size must be >=32 and divisible by 2**encoder_depth")
    if not filters or any(int(f) <= 0 for f in filters):
        raise ValueError("filters must be a nonempty sequence of positive integers")


def _head(x, n_classes: int, dropout: float, seed: int):
    """The same head and explicit initialization are used within each pair."""
    x = layers.GlobalAveragePooling2D(name="global_pool")(x)
    x = layers.Dense(128, activation="relu", name="head_dense",
                     kernel_initializer=keras.initializers.GlorotUniform(seed=seed))(x)
    x = layers.Dropout(dropout, seed=seed + 1, name="head_dropout")(x)
    return layers.Dense(n_classes, activation="softmax", name="class_probabilities",
                        kernel_initializer=keras.initializers.GlorotUniform(seed=seed + 2))(x)


def build_cnn(n_classes: int, image_size: int = 128,
              filters: Sequence[int] = (32, 64), dropout: float = 0.0,
              batch_norm: bool = False, seed: int = 42):
    """Custom CNN; each convolution is followed by optional BN, ReLU and pooling."""
    _check_shape(image_size, filters)
    inputs = keras.Input((image_size, image_size, 3), name="rgb_pixels")
    x = layers.Rescaling(1.0 / 255, name="pixel_scaling")(inputs)
    for index, width in enumerate(filters):
        x = layers.Conv2D(int(width), 3, padding="same", use_bias=not batch_norm,
                          kernel_initializer=keras.initializers.GlorotUniform(seed=seed + 10 + index),
                          name=f"conv_{index + 1}")(x)
        if batch_norm:
            x = layers.BatchNormalization(name=f"batch_norm_{index + 1}")(x)
        x = layers.Activation("relu", name=f"relu_{index + 1}")(x)
        x = layers.MaxPooling2D(name=f"pool_{index + 1}")(x)
    return keras.Model(inputs, _head(x, n_classes, dropout, seed), name="custom_cnn")


def build_encoder(image_size: int = 128, filters: Sequence[int] = (32, 64, 128),
                  seed: int = 42):
    """Raw-pixel encoder shared by reconstruction and supervised transfer."""
    _check_shape(image_size, filters)
    inputs = keras.Input((image_size, image_size, 3), name="encoder_rgb_pixels")
    x = layers.Rescaling(1.0 / 255, name="encoder_pixel_scaling")(inputs)
    for index, width in enumerate(filters):
        x = layers.Conv2D(int(width), 3, padding="same", activation="relu",
                          kernel_initializer=keras.initializers.GlorotUniform(seed=seed + 20 + index),
                          name=f"encoder_conv_{index + 1}")(x)
        x = layers.MaxPooling2D(name=f"encoder_pool_{index + 1}")(x)
    return keras.Model(inputs, x, name="encoder")


def build_autoencoder(image_size: int = 128, filters: Sequence[int] = (32, 64, 128),
                      seed: int = 42):
    encoder = build_encoder(image_size, filters, seed)
    inputs = keras.Input((image_size, image_size, 3), name="rgb_pixels")
    x = encoder(inputs)
    for index, width in enumerate(reversed(filters)):
        x = layers.UpSampling2D(name=f"upsample_{index + 1}")(x)
        x = layers.Conv2D(int(width), 3, padding="same", activation="relu",
                          name=f"decoder_conv_{index + 1}")(x)
    outputs = layers.Conv2D(3, 3, padding="same", activation="sigmoid",
                            name="reconstructed_rgb_0_1")(x)
    return keras.Model(inputs, outputs, name="convolutional_autoencoder")


def build_encoder_classifier(n_classes: int, image_size: int = 128,
                             filters: Sequence[int] = (32, 64, 128),
                             encoder=None, dropout: float = 0.4, seed: int = 42):
    if encoder is None:
        encoder = build_encoder(image_size, filters, seed)
    encoder.trainable = True  # Both matched classifiers fine-tune all encoder weights.
    inputs = keras.Input((image_size, image_size, 3), name="rgb_pixels")
    outputs = _head(encoder(inputs), n_classes, dropout, seed)
    return keras.Model(inputs, outputs, name="encoder_classifier")


def build_mobilenet(n_classes: int, image_size: int = 128, pretrained: bool = True,
                    alpha: float = 1.0, dropout: float = 0.4, seed: int = 42):
    """Frozen ImageNet transfer versus fully trainable random initialization.

    ImageNet mode may download official Keras weights on its first use. The
    scratch path never downloads pretrained weights. Calling the frozen base
    with training=False prevents batch-normalization updates during head fitting.
    """
    if image_size < 32:
        raise ValueError("MobileNetV2 needs image_size >= 32")
    base = keras.applications.MobileNetV2(
        include_top=False, weights="imagenet" if pretrained else None,
        input_shape=(image_size, image_size, 3), alpha=alpha,
    )
    base.trainable = not pretrained
    inputs = keras.Input((image_size, image_size, 3), name="rgb_pixels")
    x = layers.Rescaling(1.0 / 127.5, offset=-1.0, name="mobilenet_scaling")(inputs)
    x = base(x, training=False) if pretrained else base(x)
    outputs = _head(x, n_classes, dropout, seed)
    return keras.Model(inputs, outputs,
                       name="mobilenet_imagenet" if pretrained else "mobilenet_scratch")


def make_optimizer(name: str, learning_rate: float = 0.001,
                   sgd_learning_rate: float | None = None):
    if name.lower() == "adam":
        return keras.optimizers.Adam(learning_rate=learning_rate)
    if name.lower() == "sgd":
        return keras.optimizers.SGD(
            learning_rate=sgd_learning_rate if sgd_learning_rate is not None else learning_rate,
            momentum=0.9,
        )
    raise ValueError(f"Unsupported optimizer: {name!r}; choose adam or sgd")
