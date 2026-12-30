"""Real-time building damage inference and transparent Demo Preview fallback."""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import cv2
import numpy as np
from PIL import Image

cv2.setNumThreads(0)

from config import (
    DAMAGE_CLASSES,
    DAMAGE_INFO,
    FALLBACK_MODEL_PATHS,
    IMG_SIZE,
    LOW_CONFIDENCE_THRESHOLD,
    MODEL_METADATA_PATH,
)
from model.preprocess import extract_visual_damage_features, preprocess_for_model
from utils.helpers import load_json_if_exists
from utils.image_utils import load_pil_image

logger = logging.getLogger(__name__)


@dataclass
class PredictionResult:
    """Structured result returned by DamagePredictor.predict()."""

    predicted_class: str
    confidence_score: float  # 0.0 - 100.0
    class_probabilities: Dict[str, float]  # class_name -> 0.0 - 100.0
    damage_severity: str
    inspection_priority: str
    priority_rank: int
    recommended_action: str
    is_low_confidence: bool
    is_demo: bool
    model_name: str
    inference_time_ms: float
    explanation: str = ""
    visual_features: Dict[str, float] = field(default_factory=dict)
    warning: Optional[str] = None


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


def _find_saved_model_path(explicit_path: Optional[Path | str] = None) -> Optional[Path]:
    """Locate a trained Keras model file if present."""
    if explicit_path is not None:
        candidate = Path(explicit_path)
        return candidate if candidate.exists() and candidate.is_file() else None
    for candidate in FALLBACK_MODEL_PATHS:
        if candidate.exists() and candidate.is_file():
            return candidate
    return None


class DamagePredictor:
    """Loads a trained Keras model for inference, with an honest Demo Preview fallback."""

    def __init__(
        self,
        model_path: Optional[Path | str] = None,
        metadata_path: Optional[Path | str] = None,
        allow_demo_fallback: bool = True,
    ) -> None:
        self._explicit_model_path = Path(model_path) if model_path is not None else None
        self._metadata_path = (
            Path(metadata_path) if metadata_path is not None else MODEL_METADATA_PATH
        )
        self.allow_demo_fallback = allow_demo_fallback

        self.model = None
        self.model_path: Optional[Path] = None
        self.metadata: Dict[str, Any] = {}
        self.classes: List[str] = list(DAMAGE_CLASSES)
        self.input_size: Tuple[int, int] = IMG_SIZE
        self.normalization: str = "mobilenet_v2"
        self.load_error: Optional[str] = None
        self.model_loaded: bool = False

        self._try_load_model()

    def _try_load_model(self) -> None:
        """Attempt to load a real TensorFlow/Keras saved model."""
        found_path = _find_saved_model_path(self._explicit_model_path)
        if found_path is None:
            self.load_error = None
            self.model_loaded = False
            self.model = None
            self.model_path = None
            return

        meta = load_json_if_exists(self._metadata_path) or {}
        # If explicit model has sibling metadata JSON, prefer it
        sibling_meta = load_json_if_exists(found_path.with_suffix(".metadata.json"))
        if sibling_meta:
            meta = sibling_meta

        try:
            import tensorflow as tf  # type: ignore

            loaded = tf.keras.models.load_model(str(found_path), compile=False)
            self.model = loaded
            self.model_path = found_path
            self.metadata = meta

            classes_from_meta = meta.get("classes")
            if isinstance(classes_from_meta, list) and len(classes_from_meta) == 4:
                self.classes = [str(c) for c in classes_from_meta]
            else:
                self.classes = list(DAMAGE_CLASSES)

            img_sz = meta.get("img_size")
            if isinstance(img_sz, list) and len(img_sz) == 2:
                self.input_size = (int(img_sz[0]), int(img_sz[1]))
            else:
                # Infer spatial shape directly from loaded model input tensor
                in_shape = loaded.input_shape
                if isinstance(in_shape, (list, tuple)) and len(in_shape) == 4:
                    h, w = in_shape[1], in_shape[2]
                    if h and w:
                        self.input_size = (int(w), int(h))

            norm = str(meta.get("normalization", "")).strip()
            if norm in {"mobilenet_v2", "rescale"}:
                self.normalization = norm
            elif "cnn" in found_path.name.lower():
                self.normalization = "rescale"
            else:
                self.normalization = "mobilenet_v2"

            self.model_loaded = True
            self.load_error = None
            logger.info("Loaded SiteScan model from %s", found_path)
        except Exception as exc:
            self.model = None
            self.model_path = None
            self.model_loaded = False
            self.load_error = f"Failed to load model '{found_path.name}': {exc}"
            logger.exception(self.load_error)

    @property
    def status_summary(self) -> Dict[str, Any]:
        """Return structured status metadata for sidebar/UI banners."""
        return {
            "model_loaded": self.model_loaded,
            "model_path": str(self.model_path) if self.model_path else None,
            "model_name": self.metadata.get(
                "model_name",
                self.model_path.stem if self.model_path else "Not Loaded (Demo Preview)",
            ),
            "architecture": self.metadata.get("architecture", "Unknown"),
            "normalization": self.normalization,
            "input_size": list(self.input_size),
            "load_error": self.load_error,
            "trained_at": self.metadata.get("trained_at"),
            "dataset_name": self.metadata.get("dataset_name"),
        }

    def predict(
        self,
        source: bytes | Path | str | Image.Image,
        force_demo: bool = False,
    ) -> PredictionResult:
        """Classify a building image using the loaded AI model or Demo Preview."""
        if not force_demo and self.model_loaded and self.model is not None:
            return self._predict_with_keras(source)

        if not self.allow_demo_fallback and not force_demo:
            raise RuntimeError(
                self.load_error
                or "No trained SiteScan AI model found in model/saved_model/. "
                "Please train a model using training/train.py first."
            )
        return self._predict_demo_visual_heuristic(source)

    def _predict_with_keras(
        self, source: bytes | Path | str | Image.Image
    ) -> PredictionResult:
        """Execute real TensorFlow/Keras forward pass."""
        t0 = time.perf_counter()
        try:
            tensor = preprocess_for_model(
                source,
                target_size=self.input_size,
                normalization=self.normalization,
            )
            raw_out = self.model(tensor, training=False)
            raw_preds = np.asarray(raw_out.numpy() if hasattr(raw_out, "numpy") else raw_out)[0]
        except Exception as exc:
            raise RuntimeError(f"AI model inference failed: {exc}") from exc

        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        # Ensure valid probability distribution summing to 1
        probs = np.clip(raw_preds.astype(np.float64), 0.0, None)
        prob_sum = float(probs.sum())
        if prob_sum <= 0.0 or not np.isclose(prob_sum, 1.0, atol=1e-2):
            probs = _softmax(raw_preds.astype(np.float64))
        else:
            probs = probs / prob_sum

        if len(probs) != len(self.classes):
            raise RuntimeError(
                f"Model output dimension ({len(probs)}) does not match "
                f"expected class count ({len(self.classes)})."
            )

        best_idx = int(np.argmax(probs))
        predicted_class = self.classes[best_idx]
        if predicted_class not in DAMAGE_INFO:
            raise RuntimeError(f"Model produced unrecognized class: {predicted_class!r}")

        prob_dict = {
            cls_name: round(float(probs[i]) * 100.0, 2)
            for i, cls_name in enumerate(self.classes)
        }
        confidence_pct = prob_dict[predicted_class]
        info = DAMAGE_INFO[predicted_class]
        is_low_conf = confidence_pct < LOW_CONFIDENCE_THRESHOLD

        model_label = str(
            self.metadata.get("model_name")
            or (self.model_path.stem if self.model_path else "Keras Model")
        )
        warning_msg = None
        if is_low_conf:
            warning_msg = (
                f"Low confidence prediction ({confidence_pct:.1f}% < "
                f"{LOW_CONFIDENCE_THRESHOLD:.0f}% threshold). Recommend manual "
                "engineer review of this image."
            )

        explanation = (
            f"Classified by trained model '{model_label}' ({self.normalization} "
            f"normalization, {self.input_size[0]}×{self.input_size[1]} input). "
            f"Top class '{predicted_class}' received {confidence_pct:.1f}% softmax probability. "
            f"{info['description']}"
        )

        return PredictionResult(
            predicted_class=predicted_class,
            confidence_score=confidence_pct,
            class_probabilities=prob_dict,
            damage_severity=str(info["severity"]),
            inspection_priority=str(info["priority"]),
            priority_rank=int(info["priority_rank"]),
            recommended_action=str(info["recommended_action"]),
            is_low_confidence=is_low_conf,
            is_demo=False,
            model_name=model_label,
            inference_time_ms=round(elapsed_ms, 2),
            explanation=explanation,
            warning=warning_msg,
        )

    def _predict_demo_visual_heuristic(
        self, source: bytes | Path | str | Image.Image
    ) -> PredictionResult:
        """Deterministic, transparent OpenCV heuristic used ONLY in Demo Mode.

        Produces repeatable scores derived directly from measurable image
        properties (no random numbers, no hardcoded confidence values).
        Explicitly flagged with ``is_demo=True``.
        """
        t0 = time.perf_counter()
        feats = extract_visual_damage_features(source)

        # Compute a bounded visual distress index [0, 1] from measurable cues
        distress_index = (
            0.26 * feats["orientation_disorder"]
            + 0.22 * np.clip(feats["edge_density"] / 0.16, 0.0, 1.0)
            + 0.18 * feats["texture_roughness"]
            + 0.16 * np.clip(feats["dark_ratio"] / 0.35, 0.0, 1.0)
            + 0.10 * feats["low_sat_ratio"]
            + 0.08 * feats["spatial_irregularity"]
        )
        distress_index = float(np.clip(distress_index, 0.0, 1.0))

        # Smooth distance-based logits around prototype distress centers
        # so the distribution varies transparently with the measured index.
        centers = np.array([0.22, 0.42, 0.62, 0.80], dtype=np.float64)
        temperature = 0.11
        logits = -np.abs(distress_index - centers) / temperature
        probs = _softmax(logits)

        best_idx = int(np.argmax(probs))
        predicted_class = DAMAGE_CLASSES[best_idx]
        prob_dict = {
            cls_name: round(float(probs[i]) * 100.0, 2)
            for i, cls_name in enumerate(DAMAGE_CLASSES)
        }
        confidence_pct = prob_dict[predicted_class]
        info = DAMAGE_INFO[predicted_class]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        explanation = (
            "DEMO PREVIEW ONLY (Untrained Visual Heuristic — NOT an AI Model). "
            f"Derived deterministically from image features: distress index = "
            f"{distress_index:.3f} (edge density {feats['edge_density']:.3f}, "
            f"orientation disorder {feats['orientation_disorder']:.3f}, "
            f"texture roughness {feats['texture_roughness']:.3f}, "
            f"dark/shadow ratio {feats['dark_ratio']:.3f}, "
            f"low-saturation ratio {feats['low_sat_ratio']:.3f}, "
            f"spatial irregularity {feats['spatial_irregularity']:.3f}). "
            "Train a MobileNetV2/CNN model on xBD to replace this preview with "
            "genuine deep learning classification."
        )

        warning = (
            "Demo Preview Mode is active because no trained model file was found. "
            "Do NOT interpret this score as an actual AI damage assessment."
        )
        if self.load_error:
            warning = f"{self.load_error} | {warning}"

        return PredictionResult(
            predicted_class=predicted_class,
            confidence_score=confidence_pct,
            class_probabilities=prob_dict,
            damage_severity=str(info["severity"]),
            inspection_priority=str(info["priority"]),
            priority_rank=int(info["priority_rank"]),
            recommended_action=str(info["recommended_action"]),
            is_low_confidence=confidence_pct < LOW_CONFIDENCE_THRESHOLD,
            is_demo=True,
            model_name="DEMO_VISUAL_HEURISTIC (Not Trained AI)",
            inference_time_ms=round(elapsed_ms, 2),
            explanation=explanation,
            visual_features={**feats, "distress_index": round(distress_index, 4)},
            warning=warning,
        )

    def generate_gradcam_overlay(
        self,
        source: bytes | Path | str | Image.Image,
        class_index: Optional[int] = None,
        alpha: float = 0.42,
    ) -> Optional[Image.Image]:
        """Generate a Grad-CAM attention overlay when a real Keras model is loaded."""
        if not self.model_loaded or self.model is None:
            return None
        try:
            import tensorflow as tf  # type: ignore

            def _is_4d_conv(layer) -> bool:
                if not isinstance(layer, (tf.keras.layers.Conv2D, tf.keras.layers.ReLU)):
                    return False
                try:
                    shape = layer.output.shape
                except Exception:
                    shape = getattr(layer, "output_shape", ())
                return len(shape) == 4

            # Find last 4D feature map layer (works for Keras 2 & Keras 3, CNN & MobileNetV2)
            target_layer = None
            target_model = self.model
            for layer in reversed(self.model.layers):
                if isinstance(layer, tf.keras.Model):
                    for inner in reversed(layer.layers):
                        if _is_4d_conv(inner):
                            target_layer = inner
                            target_model = layer
                            break
                    if target_layer is not None:
                        break
                elif _is_4d_conv(layer):
                    target_layer = layer
                    target_model = self.model
                    break

            if target_layer is None:
                return None

            tensor = preprocess_for_model(
                source,
                target_size=self.input_size,
                normalization=self.normalization,
            )
            tf_tensor = tf.convert_to_tensor(tensor)

            if target_model is self.model:
                grad_model = tf.keras.Model(
                    inputs=self.model.input,
                    outputs=[target_layer.output, self.model.output],
                )
                with tf.GradientTape() as tape:
                    conv_outputs, preds = grad_model(tf_tensor, training=False)
                    if class_index is None:
                        class_index = int(tf.argmax(preds[0]))
                    score = preds[:, class_index]
                grads = tape.gradient(score, conv_outputs)
            else:
                # For nested backbone (MobileNetV2), build proxy scoring from pooled feature maps
                conv_model = tf.keras.Model(
                    inputs=target_model.input, outputs=target_layer.output
                )
                conv_outputs = conv_model(tf_tensor, training=False)
                # Activation magnitude map fallback for nested functional models
                heatmap = np.mean(np.maximum(conv_outputs[0].numpy(), 0), axis=-1)
                grads = None

            if grads is not None:
                pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
                conv_out = conv_outputs[0]
                heatmap = tf.reduce_sum(conv_out * pooled_grads, axis=-1).numpy()
                heatmap = np.maximum(heatmap, 0)

            max_val = float(np.max(heatmap))
            if max_val <= 1e-8:
                return None
            heatmap = heatmap / max_val

            pil_img = load_pil_image(source)
            orig_rgb = np.asarray(pil_img, dtype=np.uint8)
            h, w = orig_rgb.shape[:2]
            hm_resized = cv2.resize(heatmap, (w, h))
            hm_uint8 = np.uint8(255 * hm_resized)
            hm_color = cv2.applyColorMap(hm_uint8, cv2.COLORMAP_JET)
            hm_rgb = cv2.cvtColor(hm_color, cv2.COLOR_BGR2RGB)
            blended = cv2.addWeighted(orig_rgb, 1.0 - alpha, hm_rgb, alpha, 0)
            return Image.fromarray(blended)
        except Exception as exc:
            logger.warning("Grad-CAM generation skipped: %s", exc)
            return None
