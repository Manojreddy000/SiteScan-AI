"""Keras/TensorFlow model builders for SiteScan building damage classification."""

from __future__ import annotations

from typing import Tuple

from config import DAMAGE_CLASSES, IMG_SIZE


def _import_tf():
    try:
        import tensorflow as tf  # type: ignore

        return tf
    except ImportError as exc:
        raise RuntimeError(
            "TensorFlow is required to build or train SiteScan models. "
            "Install dependencies via: pip install -r requirements.txt"
        ) from exc


def build_augmentation_pipeline(name: str = "data_augmentation"):
    """Build a Keras data augmentation Sequential block for training."""
    tf = _import_tf()
    layers = tf.keras.layers
    return tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.08),
            layers.RandomZoom(0.10),
            layers.RandomContrast(0.15),
        ],
        name=name,
    )


def build_mobilenetv2_model(
    num_classes: int = len(DAMAGE_CLASSES),
    input_shape: Tuple[int, int, int] = (*IMG_SIZE, 3),
    dropout_rate: float = 0.35,
    dense_units: int = 256,
    learning_rate: float = 1e-4,
    weights: str | None = "imagenet",
    use_augmentation: bool = True,
):
    """Build a MobileNetV2 transfer-learning classifier for 4 damage levels.

    Expects inputs normalized to ``[-1, 1]`` (``mobilenet_v2`` preprocessing).
    """
    tf = _import_tf()
    layers = tf.keras.layers

    inputs = tf.keras.Input(shape=input_shape, name="building_image")
    x = inputs
    if use_augmentation:
        x = build_augmentation_pipeline()(x)

    base_model = tf.keras.applications.MobileNetV2(
        include_top=False,
        weights=weights,
        input_shape=input_shape,
    )
    base_model.trainable = False

    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.BatchNormalization(name="head_bn_1")(x)
    x = layers.Dropout(dropout_rate, name="head_dropout_1")(x)
    x = layers.Dense(dense_units, activation="relu", name="head_dense")(x)
    x = layers.BatchNormalization(name="head_bn_2")(x)
    x = layers.Dropout(dropout_rate * 0.6, name="head_dropout_2")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="damage_probabilities")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="SiteScan_MobileNetV2")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.CategoricalCrossentropy(),
        metrics=[
            tf.keras.metrics.CategoricalAccuracy(name="accuracy"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )
    return model, base_model


def unfreeze_mobilenetv2_for_finetuning(
    model,
    base_model,
    unfreeze_last_n: int = 35,
    learning_rate: float = 1e-5,
):
    """Unfreeze the top N layers of MobileNetV2 (keeping BatchNorm frozen)."""
    tf = _import_tf()
    base_model.trainable = True
    total_layers = len(base_model.layers)
    cutoff = max(0, total_layers - int(unfreeze_last_n))

    for i, layer in enumerate(base_model.layers):
        if i < cutoff or isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
        else:
            layer.trainable = True

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.CategoricalCrossentropy(),
        metrics=[
            tf.keras.metrics.CategoricalAccuracy(name="accuracy"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )
    return model


def build_custom_cnn_model(
    num_classes: int = len(DAMAGE_CLASSES),
    input_shape: Tuple[int, int, int] = (*IMG_SIZE, 3),
    dropout_rate: float = 0.35,
    learning_rate: float = 1e-3,
    use_augmentation: bool = True,
):
    """Build a compact CNN trained from scratch for offline environments.

    Expects inputs normalized to ``[0, 1]`` (``rescale`` preprocessing).
    """
    tf = _import_tf()
    layers = tf.keras.layers

    inputs = tf.keras.Input(shape=input_shape, name="building_image")
    x = inputs
    if use_augmentation:
        x = build_augmentation_pipeline()(x)

    for idx, filters in enumerate((32, 64, 128, 256), start=1):
        x = layers.Conv2D(
            filters, (3, 3), padding="same", activation="relu", name=f"conv_block{idx}_a"
        )(x)
        x = layers.BatchNormalization(name=f"bn_block{idx}_a")(x)
        x = layers.Conv2D(
            filters, (3, 3), padding="same", activation="relu", name=f"conv_block{idx}_b"
        )(x)
        x = layers.BatchNormalization(name=f"bn_block{idx}_b")(x)
        if idx < 4:
            x = layers.MaxPooling2D((2, 2), name=f"pool_block{idx}")(x)
            x = layers.Dropout(0.15 + 0.05 * idx, name=f"drop_block{idx}")(x)

    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dense(192, activation="relu", name="head_dense")(x)
    x = layers.BatchNormalization(name="head_bn")(x)
    x = layers.Dropout(dropout_rate, name="head_dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="damage_probabilities")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="SiteScan_CustomCNN")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.CategoricalCrossentropy(),
        metrics=[
            tf.keras.metrics.CategoricalAccuracy(name="accuracy"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )
    return model
