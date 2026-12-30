"""End-to-end training script for SiteScan MobileNetV2 / Custom CNN classifiers.

Example usage:
    python -m training.train \
        --data-dir data/prepared_dataset \
        --arch mobilenetv2 \
        --epochs 20 \
        --fine-tune-epochs 10 \
        --batch-size 32
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import numpy as np
from sklearn.utils.class_weight import compute_class_weight

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import (  # noqa: E402
    CLASS_FOLDER_SLUGS,
    DAMAGE_CLASSES,
    IMG_SIZE,
    MODEL_DIR,
    MODEL_METADATA_PATH,
    TRAINING_HISTORY_PATH,
)
from model.train_model import (  # noqa: E402
    build_custom_cnn_model,
    build_mobilenetv2_model,
    unfreeze_mobilenetv2_for_finetuning,
)
from training.evaluate import evaluate_keras_model  # noqa: E402


def _make_tf_dataset(
    directory: Path,
    class_slugs: List[str],
    batch_size: int,
    normalization: str,
    shuffle: bool,
    seed: int = 42,
):
    import tensorflow as tf  # type: ignore

    ds = tf.keras.utils.image_dataset_from_directory(
        str(directory),
        labels="inferred",
        label_mode="categorical",
        class_names=class_slugs,
        image_size=IMG_SIZE,
        batch_size=batch_size,
        shuffle=shuffle,
        seed=seed,
    )

    def _preprocess(images, labels):
        images = tf.cast(images, tf.float32)
        if normalization == "mobilenet_v2":
            images = (images / 127.5) - 1.0
        else:
            images = images / 255.0
        return images, labels

    return ds.map(_preprocess, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)


def _compute_class_weights_from_dir(train_dir: Path, class_slugs: List[str]) -> Dict[int, float]:
    allowed_exts = {".jpg", ".jpeg", ".png"}
    labels_list: List[int] = []
    for idx, slug in enumerate(class_slugs):
        folder = train_dir / slug
        if not folder.is_dir():
            continue
        count = sum(1 for p in folder.iterdir() if p.is_file() and p.suffix.lower() in allowed_exts)
        labels_list.extend([idx] * count)

    if not labels_list:
        raise RuntimeError(f"No training images found in {train_dir}.")

    unique_classes = np.unique(labels_list)
    weights = compute_class_weight(
        class_weight="balanced",
        classes=unique_classes,
        y=np.array(labels_list),
    )
    return {int(c): float(w) for c, w in zip(unique_classes, weights)}


def train(
    data_dir: Path,
    arch: str = "mobilenetv2",
    epochs: int = 20,
    fine_tune_epochs: int = 10,
    batch_size: int = 32,
    learning_rate: float = 1e-4,
    output_dir: Path = MODEL_DIR,
    no_imagenet_weights: bool = False,
    dataset_name: str = "xBD / Custom Disaster Dataset",
) -> Path:
    """Train, save, and evaluate a SiteScan damage classifier."""
    import tensorflow as tf  # type: ignore

    data_dir = Path(data_dir)
    train_dir = data_dir / "train"
    val_dir = data_dir / "val"
    test_dir = data_dir / "test"

    for req in (train_dir, val_dir):
        if not req.is_dir():
            raise FileNotFoundError(
                f"Expected split directory '{req}' not found.\n"
                "Run `python -m training.dataset_preparation` first to create "
                "train/val/test class folders."
            )

    class_slugs = [CLASS_FOLDER_SLUGS[c] for c in DAMAGE_CLASSES]
    for split_path in (train_dir, val_dir):
        missing = [s for s in class_slugs if not (split_path / s).is_dir()]
        if missing:
            raise FileNotFoundError(
                f"Split directory '{split_path}' is missing class folders: {missing}"
            )

    normalization = "mobilenet_v2" if arch == "mobilenetv2" else "rescale"
    train_ds = _make_tf_dataset(train_dir, class_slugs, batch_size, normalization, shuffle=True)
    val_ds = _make_tf_dataset(val_dir, class_slugs, batch_size, normalization, shuffle=False)
    class_weights = _compute_class_weights_from_dir(train_dir, class_slugs)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_filename = (
        "sitescan_mobilenetv2.keras" if arch == "mobilenetv2" else "sitescan_cnn.keras"
    )
    model_out_path = output_dir / model_filename

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(model_out_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=6,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.3,
            patience=3,
            min_lr=1e-7,
            verbose=1,
        ),
        tf.keras.callbacks.CSVLogger(str(output_dir / "training_log.csv")),
    ]

    if arch == "mobilenetv2":
        model, base_model = build_mobilenetv2_model(
            num_classes=len(DAMAGE_CLASSES),
            learning_rate=learning_rate,
            weights=None if no_imagenet_weights else "imagenet",
        )
    else:
        base_model = None
        model = build_custom_cnn_model(
            num_classes=len(DAMAGE_CLASSES),
            learning_rate=learning_rate if learning_rate != 1e-4 else 1e-3,
        )

    print(f"=== SiteScan Stage 1 Training ({arch}) ===")
    print(f"Class weights (imbalance handling): {class_weights}")
    history1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        class_weight=class_weights,
        callbacks=callbacks,
    )

    combined_history: Dict[str, List[float]] = {
        k: [float(v) for v in vals] for k, vals in history1.history.items()
    }

    # Optional Stage 2 fine-tuning for MobileNetV2
    if arch == "mobilenetv2" and base_model is not None and fine_tune_epochs > 0:
        print(f"\n=== SiteScan Stage 2 Fine-Tuning (top 35 MobileNetV2 layers) ===")
        unfreeze_mobilenetv2_for_finetuning(
            model, base_model, unfreeze_last_n=35, learning_rate=max(learning_rate * 0.1, 1e-6)
        )
        history2 = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=fine_tune_epochs,
            class_weight=class_weights,
            callbacks=callbacks,
        )
        for k, vals in history2.history.items():
            combined_history.setdefault(k, []).extend(float(v) for v in vals)

    # Save final model only if checkpoint did not write one yet
    if not model_out_path.exists():
        model.save(str(model_out_path))

    # Persist metadata & training curves
    metadata = {
        "model_name": f"SiteScan {arch.upper()}",
        "architecture": arch,
        "classes": DAMAGE_CLASSES,
        "class_slugs": class_slugs,
        "img_size": list(IMG_SIZE),
        "normalization": normalization,
        "dataset_name": dataset_name,
        "class_weights": {str(k): round(v, 4) for k, v in class_weights.items()},
        "epochs_stage1": epochs,
        "epochs_stage2": fine_tune_epochs if arch == "mobilenetv2" else 0,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
    }
    (output_dir / MODEL_METADATA_PATH.name).write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    (output_dir / TRAINING_HISTORY_PATH.name).write_text(
        json.dumps(combined_history, indent=2), encoding="utf-8"
    )

    # Evaluate honestly on held-out test split if present
    if test_dir.is_dir():
        print(f"\n=== Evaluating on held-out test split: {test_dir} ===")
        eval_res = evaluate_keras_model(
            model_path=model_out_path,
            test_dir=test_dir,
            batch_size=batch_size,
            save_dir=output_dir,
            normalization=normalization,
        )
        print(
            f"Test Accuracy: {eval_res['accuracy'] * 100:.2f}% | "
            f"Weighted F1: {eval_res['f1_weighted'] * 100:.2f}%"
        )

    print(f"\nTraining complete. Model saved to: {model_out_path}")
    return model_out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SiteScan building damage classifier.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory with train/val(/test) splits.")
    parser.add_argument("--arch", choices=["mobilenetv2", "cnn"], default="mobilenetv2")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--fine-tune-epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--output-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--no-imagenet-weights", action="store_true")
    parser.add_argument("--dataset-name", type=str, default="xBD / Custom Disaster Dataset")
    args = parser.parse_args()

    train(
        data_dir=args.data_dir,
        arch=args.arch,
        epochs=args.epochs,
        fine_tune_epochs=args.fine_tune_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        output_dir=args.output_dir,
        no_imagenet_weights=args.no_imagenet_weights,
        dataset_name=args.dataset_name,
    )


if __name__ == "__main__":
    main()
