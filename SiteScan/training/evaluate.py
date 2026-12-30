"""Model evaluation CLI and utilities using real Scikit-learn metrics."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import (  # noqa: E402
    CLASS_FOLDER_SLUGS,
    CONFUSION_MATRIX_PATH,
    DAMAGE_CLASSES,
    DEFAULT_MODEL_PATH,
    EVALUATION_REPORT_PATH,
    IMG_SIZE,
    MODEL_METADATA_PATH,
)
from utils.helpers import load_json_if_exists  # noqa: E402


def evaluate_keras_model(
    model_path: Path,
    test_dir: Path,
    batch_size: int = 32,
    save_dir: Optional[Path] = None,
    normalization: Optional[str] = None,
) -> Dict[str, Any]:
    """Evaluate a saved Keras model on a labeled test directory."""
    import tensorflow as tf  # type: ignore

    model_path = Path(model_path)
    test_dir = Path(test_dir)
    if not model_path.exists():
        raise FileNotFoundError(f"Trained model not found: {model_path}")
    if not test_dir.exists():
        raise FileNotFoundError(f"Test dataset directory not found: {test_dir}")

    meta = load_json_if_exists(MODEL_METADATA_PATH) or {}
    norm = normalization or str(
        meta.get("normalization", "rescale" if "cnn" in model_path.name.lower() else "mobilenet_v2")
    )
    class_slugs = [CLASS_FOLDER_SLUGS[c] for c in DAMAGE_CLASSES]
    missing_folders = [s for s in class_slugs if not (test_dir / s).is_dir()]
    if missing_folders:
        raise FileNotFoundError(
            f"Test directory '{test_dir}' is missing class subfolders: {missing_folders}"
        )

    model = tf.keras.models.load_model(str(model_path), compile=False)
    in_shape = model.input_shape
    if isinstance(in_shape, (list, tuple)) and len(in_shape) == 4 and in_shape[1] and in_shape[2]:
        target_img_size = (int(in_shape[1]), int(in_shape[2]))
    else:
        target_img_size = IMG_SIZE

    ds = tf.keras.utils.image_dataset_from_directory(
        str(test_dir),
        labels="inferred",
        label_mode="categorical",
        class_names=class_slugs,
        image_size=target_img_size,
        batch_size=batch_size,
        shuffle=False,
    )

    def _norm(x, y):
        x = tf.cast(x, tf.float32)
        if norm == "mobilenet_v2":
            x = (x / 127.5) - 1.0
        else:
            x = x / 255.0
        return x, y

    ds = ds.map(_norm, num_parallel_calls=tf.data.AUTOTUNE)

    y_true_list: List[np.ndarray] = []
    y_prob_list: List[np.ndarray] = []

    for batch_x, batch_y in ds:
        out = model(batch_x, training=False)
        probs = out.numpy() if hasattr(out, "numpy") else np.asarray(out)
        y_true_list.append(batch_y.numpy())
        y_prob_list.append(probs)

    if not y_true_list:
        raise RuntimeError(f"No evaluation images found in {test_dir}.")

    y_true = np.argmax(np.concatenate(y_true_list, axis=0), axis=1)
    y_prob = np.concatenate(y_prob_list, axis=0)
    y_pred = np.argmax(y_prob, axis=1)

    labels_idx = list(range(len(DAMAGE_CLASSES)))
    cm = confusion_matrix(y_true, y_pred, labels=labels_idx)
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=labels_idx,
        target_names=DAMAGE_CLASSES,
        output_dict=True,
        zero_division=0,
    )

    eval_payload: Dict[str, Any] = {
        "model_path": str(model_path),
        "test_dir": str(test_dir),
        "num_test_samples": int(len(y_true)),
        "normalization": norm,
        "classes": DAMAGE_CLASSES,
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_weighted": round(
            float(precision_score(y_true, y_pred, average="weighted", zero_division=0)), 4
        ),
        "recall_weighted": round(
            float(recall_score(y_true, y_pred, average="weighted", zero_division=0)), 4
        ),
        "f1_weighted": round(
            float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4
        ),
        "precision_macro": round(
            float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4
        ),
        "recall_macro": round(
            float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4
        ),
        "f1_macro": round(
            float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4
        ),
        "per_class_report": report_dict,
        "confusion_matrix": cm.tolist(),
    }

    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        (save_dir / EVALUATION_REPORT_PATH.name).write_text(
            json.dumps(eval_payload, indent=2), encoding="utf-8"
        )
        (save_dir / CONFUSION_MATRIX_PATH.name).write_text(
            json.dumps({"classes": DAMAGE_CLASSES, "matrix": cm.tolist()}, indent=2),
            encoding="utf-8",
        )
    return eval_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained SiteScan Keras model.")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--test-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--save-dir", type=Path, default=EVALUATION_REPORT_PATH.parent)
    parser.add_argument("--normalization", choices=["mobilenet_v2", "rescale"], default=None)
    args = parser.parse_args()

    result = evaluate_keras_model(
        model_path=args.model_path,
        test_dir=args.test_dir,
        batch_size=args.batch_size,
        save_dir=args.save_dir,
        normalization=args.normalization,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
