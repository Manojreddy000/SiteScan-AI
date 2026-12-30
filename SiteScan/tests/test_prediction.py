"""Unit tests for image validation, preprocessing, Demo heuristic, Keras model & xBD pipeline."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import DAMAGE_CLASSES  # noqa: E402
from model.predict import DamagePredictor  # noqa: E402
from model.preprocess import extract_visual_damage_features, preprocess_for_model  # noqa: E402
from model.train_model import build_custom_cnn_model  # noqa: E402
from training.dataset_preparation import parse_wkt_polygon_bbox, prepare_xbd_dataset  # noqa: E402
from training.evaluate import evaluate_keras_model  # noqa: E402
from utils.image_utils import compute_image_quality, ensure_sample_illustrations  # noqa: E402
from utils.validation import validate_image_bytes  # noqa: E402


def _make_png_bytes(width: int = 240, height: int = 240, color=(120, 140, 160)) -> bytes:
    img = Image.new("RGB", (width, height), color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_validate_image_bytes_valid_and_invalid() -> None:
    good = _make_png_bytes(256, 256)
    res_ok = validate_image_bytes("building.png", good)
    assert res_ok.is_valid is True
    assert res_ok.image_format == "PNG"
    assert res_ok.width == 256 and res_ok.height == 256

    res_ext = validate_image_bytes("doc.pdf", good)
    assert res_ext.is_valid is False

    res_empty = validate_image_bytes("empty.jpg", b"")
    assert res_empty.is_valid is False

    res_corrupt = validate_image_bytes("bad.jpg", b"not-a-real-jpeg")
    assert res_corrupt.is_valid is False

    res_small = validate_image_bytes("tiny.png", _make_png_bytes(16, 16))
    assert res_small.is_valid is False

    res_big = validate_image_bytes("huge.png", good, max_size_bytes=100)
    assert res_big.is_valid is False


def test_preprocessing_and_quality() -> None:
    img_bytes = _make_png_bytes(300, 200, color=(128, 128, 128))
    tensor_mnv2 = preprocess_for_model(img_bytes, target_size=(224, 224), normalization="mobilenet_v2")
    assert tensor_mnv2.shape == (1, 224, 224, 3)
    assert tensor_mnv2.dtype == np.float32
    assert -1.0 <= float(tensor_mnv2.min()) and float(tensor_mnv2.max()) <= 1.0

    tensor_rescale = preprocess_for_model(img_bytes, target_size=(224, 224), normalization="rescale")
    assert 0.0 <= float(tensor_rescale.min()) and float(tensor_rescale.max()) <= 1.0

    q = compute_image_quality(Image.open(io.BytesIO(img_bytes)))
    assert q["width"] == 300 and q["height"] == 200
    assert "sharpness_label" in q

    feats = extract_visual_damage_features(img_bytes)
    assert set(feats.keys()) >= {"edge_density", "texture_roughness", "orientation_disorder"}


def test_demo_predictor_is_deterministic_and_flagged(tmp_path: Path) -> None:
    samples = ensure_sample_illustrations(tmp_path / "samples")
    img_bytes = samples["Destroyed"].read_bytes()

    predictor = DamagePredictor(model_path=tmp_path / "missing.keras", allow_demo_fallback=True)
    assert predictor.model_loaded is False

    r1 = predictor.predict(img_bytes)
    r2 = predictor.predict(img_bytes)

    assert r1.is_demo is True
    assert r1.predicted_class in DAMAGE_CLASSES
    assert r1.predicted_class == r2.predicted_class
    assert r1.confidence_score == r2.confidence_score
    assert r1.class_probabilities == r2.class_probabilities
    assert abs(sum(r1.class_probabilities.values()) - 100.0) < 0.2


def test_real_keras_model_save_load_predict_and_evaluate(tmp_path: Path) -> None:
    # Build a small real CNN (no ImageNet download required), save it, load it, predict, and evaluate
    model = build_custom_cnn_model(
        num_classes=4,
        input_shape=(64, 64, 3),
        use_augmentation=False,
    )
    model_path = tmp_path / "sitescan_cnn.keras"
    model.save(str(model_path))

    meta = {
        "model_name": "Test Custom CNN",
        "architecture": "cnn",
        "classes": DAMAGE_CLASSES,
        "img_size": [64, 64],
        "normalization": "rescale",
    }
    meta_path = model_path.with_suffix(".metadata.json")
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    predictor = DamagePredictor(
        model_path=model_path,
        metadata_path=meta_path,
        allow_demo_fallback=False,
    )
    assert predictor.model_loaded is True

    arr = np.zeros((128, 128, 3), dtype=np.uint8)
    arr[:, :, 0] = np.linspace(40, 220, 128, dtype=np.uint8)
    arr[:, :, 1] = np.linspace(200, 60, 128, dtype=np.uint8)[:, None]
    arr[24:96, 24:96, 2] = 190
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    test_img = buf.getvalue()
    pred = predictor.predict(test_img)
    assert pred.is_demo is False
    assert pred.predicted_class in DAMAGE_CLASSES
    assert 0.0 <= pred.confidence_score <= 100.0
    assert abs(sum(pred.class_probabilities.values()) - 100.0) < 0.25

    gradcam = predictor.generate_gradcam_overlay(test_img)
    assert gradcam is not None and gradcam.size == (128, 128)

    # Create tiny labeled test directory and verify real Scikit-learn evaluation
    test_dir = tmp_path / "eval_test"
    for slug in ("no_damage", "minor_damage", "major_damage", "destroyed"):
        d = test_dir / slug
        d.mkdir(parents=True, exist_ok=True)
        (d / "img1.png").write_bytes(_make_png_bytes(64, 64))

    eval_res = evaluate_keras_model(
        model_path=model_path,
        test_dir=test_dir,
        batch_size=2,
        normalization="rescale",
    )
    assert eval_res["num_test_samples"] == 4
    assert 0.0 <= eval_res["accuracy"] <= 1.0
    assert len(eval_res["confusion_matrix"]) == 4


def test_wkt_bbox_and_xbd_preparation(tmp_path: Path) -> None:
    bbox = parse_wkt_polygon_bbox("POLYGON ((10 20, 110 20, 110 120, 10 120, 10 20))")
    assert bbox == (10, 20, 110, 120)

    # Construct minimal synthetic xBD layout
    raw_xbd = tmp_path / "xbd_raw"
    img_dir = raw_xbd / "images"
    lbl_dir = raw_xbd / "labels"
    img_dir.mkdir(parents=True)
    lbl_dir.mkdir(parents=True)

    sample_img = Image.new("RGB", (300, 300), (140, 150, 160))
    sample_img.save(img_dir / "event_0001_post_disaster.png")

    features = []
    subtypes = ["no-damage", "minor-damage", "major-damage", "destroyed", "un-classified"]
    for i, st_name in enumerate(subtypes):
        x0 = 10 + (i % 3) * 80
        y0 = 10 + (i // 3) * 110
        wkt = f"POLYGON (({x0} {y0}, {x0+60} {y0}, {x0+60} {y0+60}, {x0} {y0+60}, {x0} {y0}))"
        features.append(
            {
                "properties": {"subtype": st_name, "uid": f"uid-{i}"},
                "wkt": wkt,
            }
        )

    (lbl_dir / "event_0001_post_disaster.json").write_text(
        json.dumps({"features": {"xy": features}}), encoding="utf-8"
    )

    out_dir = tmp_path / "prepared"
    summary = prepare_xbd_dataset(raw_xbd, out_dir, min_crop_px=32, val_ratio=0.25, test_ratio=0.25)
    assert summary["total_images"] == 4  # un-classified excluded!
    assert summary["skipped_unclassified"] == 1
    assert (out_dir / "dataset_summary.json").exists()


def test_damage_locator_highlights_zones_and_overlays(tmp_path: Path) -> None:
    from model.damage_locator import analyze_and_highlight_damage
    from utils.image_utils import extract_exif_gps

    samples = ensure_sample_illustrations(tmp_path / "samples")
    destroyed_bytes = samples["Destroyed"].read_bytes()

    loc = analyze_and_highlight_damage(
        destroyed_bytes,
        predicted_class="Destroyed",
        sensitivity=0.60,
        heatmap_opacity=0.45,
        show_boxes=True,
    )
    assert loc.annotated_image.size == (640, 420)
    assert loc.heatmap_overlay.size == (640, 420)
    assert loc.crack_edge_overlay.size == (640, 420)
    assert len(loc.zones) >= 1
    assert loc.affected_area_pct > 0.0
    assert loc.findings

    # PNG without EXIF GPS returns None cleanly
    assert extract_exif_gps(destroyed_bytes) is None

