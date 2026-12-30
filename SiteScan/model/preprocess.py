"""Image preprocessing and feature extraction utilities shared by training and inference."""

from __future__ import annotations

from typing import Dict, Tuple

import cv2
import numpy as np
from PIL import Image

from config import IMG_SIZE
from utils.image_utils import load_pil_image, pil_to_bgr_array


def preprocess_for_model(
    source: bytes | str | Image.Image,
    target_size: Tuple[int, int] = IMG_SIZE,
    normalization: str = "mobilenet_v2",
) -> np.ndarray:
    """Convert an image into a batched float32 tensor ready for Keras inference.

    Args:
        source: Image bytes, file path, or PIL Image.
        target_size: Spatial size (width, height), default (224, 224).
        normalization: Either ``"mobilenet_v2"`` (scales [0,255] -> [-1,1])
            or ``"rescale"`` (scales [0,255] -> [0,1]).

    Returns:
        numpy array of shape ``(1, H, W, 3)`` with dtype ``float32``.
    """
    pil_img = load_pil_image(source)
    resized = pil_img.resize(target_size, Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32)

    if normalization == "mobilenet_v2":
        arr = (arr / 127.5) - 1.0
    elif normalization == "rescale":
        arr = arr / 255.0
    else:
        raise ValueError(
            f"Unsupported normalization mode '{normalization}'. "
            "Choose 'mobilenet_v2' or 'rescale'."
        )

    return np.expand_dims(arr, axis=0)


def preprocess_array_batch(
    images: np.ndarray,
    normalization: str = "mobilenet_v2",
) -> np.ndarray:
    """Normalize a batch of RGB uint8/float arrays of shape (N, H, W, 3)."""
    arr = images.astype(np.float32)
    if normalization == "mobilenet_v2":
        return (arr / 127.5) - 1.0
    if normalization == "rescale":
        return arr / 255.0
    raise ValueError(f"Unsupported normalization mode '{normalization}'.")


def extract_visual_damage_features(
    source: bytes | str | Image.Image,
    analysis_size: Tuple[int, int] = (320, 320),
) -> Dict[str, float]:
    """Compute objective, deterministic OpenCV visual cues for Demo Preview Mode.

    These handcrafted metrics measure real properties of the submitted image
    (edge density, gradient irregularity, texture roughness, dark shadow/rubble
    fraction, and color saturation loss). They are strictly for the transparent
    untrained Demo Preview fallback and NEVER replace a trained CNN/MobileNetV2.
    """
    pil_img = load_pil_image(source).resize(analysis_size, Image.Resampling.BILINEAR)
    bgr = pil_to_bgr_array(pil_img)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    # Canny edge density (high chaotic edges correlate with rubble/cracks)
    edges = cv2.Canny(gray, 80, 180)
    edge_density = float(np.mean(edges > 0))

    # Laplacian variance (normalized texture roughness)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    texture_roughness = float(np.clip(lap_var / 2500.0, 0.0, 1.0))

    # Dark cavity / deep shadow / burnt area ratio
    dark_ratio = float(np.mean(gray < 65))

    # Low-saturation neutral concrete/dust/rubble dominance
    low_sat_ratio = float(np.mean(hsv[:, :, 1] < 55))

    # Sobel orientation entropy (structured buildings peak at 0/90 deg;
    # rubble spreads gradients across all orientations)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    strong_mask = mag > 35.0
    if np.any(strong_mask):
        hist, _ = np.histogram(ang[strong_mask] % 180.0, bins=18, range=(0.0, 180.0))
        probs = hist.astype(np.float64)
        probs /= max(probs.sum(), 1.0)
        entropy = -np.sum(probs[probs > 0] * np.log2(probs[probs > 0]))
        orientation_disorder = float(np.clip(entropy / np.log2(18.0), 0.0, 1.0))
    else:
        orientation_disorder = 0.0

    # Local intensity variance across 8x8 blocks (irregular debris scatter)
    block_stds = []
    h, w = gray.shape
    bh, bw = h // 8, w // 8
    for r in range(8):
        for c in range(8):
            patch = gray[r * bh : (r + 1) * bh, c * bw : (c + 1) * bw]
            block_stds.append(float(patch.std()))
    spatial_irregularity = float(np.clip(np.std(block_stds) / 45.0, 0.0, 1.0))

    return {
        "edge_density": round(edge_density, 4),
        "texture_roughness": round(texture_roughness, 4),
        "dark_ratio": round(dark_ratio, 4),
        "low_sat_ratio": round(low_sat_ratio, 4),
        "orientation_disorder": round(orientation_disorder, 4),
        "spatial_irregularity": round(spatial_irregularity, 4),
    }
