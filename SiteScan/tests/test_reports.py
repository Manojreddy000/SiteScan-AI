"""Unit tests for ReportLab PDF assessment report generation."""

from __future__ import annotations

import io
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reports.report_generator import generate_assessment_pdf  # noqa: E402


def _sample_record(is_demo: bool = False, is_low_conf: bool = False) -> dict:
    return {
        "id": 1,
        "assessment_code": "SS-20261230-0001",
        "image_filename": "collapsed_wing.jpg",
        "image_width": 800,
        "image_height": 600,
        "image_format": "JPEG",
        "disaster_type": "Earthquake",
        "location_label": "Ward 4, North Block",
        "notes": "Post-event street-level photo.",
        "inspector_notes": "Perimeter taped off pending engineer visit.",
        "predicted_class": "Major Damage",
        "confidence_score": 48.2 if is_low_conf else 86.7,
        "class_probabilities": {
            "No Damage": 3.1,
            "Minor Damage": 6.4,
            "Major Damage": 86.7,
            "Destroyed": 3.8,
        },
        "damage_severity": "Major",
        "inspection_priority": "High Priority",
        "priority_rank": 3,
        "recommended_action": "High-priority professional inspection required.",
        "inspection_status": "Pending",
        "is_low_confidence": is_low_conf,
        "is_demo": is_demo,
        "model_name": "DEMO_VISUAL_HEURISTIC" if is_demo else "SiteScan MOBILENETV2",
        "assessment_date": "2026-12-30",
        "assessment_time": "11:30:00",
    }


def _jpeg_bytes() -> bytes:
    img = Image.new("RGB", (640, 420), (160, 120, 100))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def test_generate_pdf_with_embedded_image() -> None:
    pdf = generate_assessment_pdf(_sample_record(is_demo=False), image_bytes=_jpeg_bytes())
    assert isinstance(pdf, bytes)
    assert pdf.startswith(b"%PDF-")
    assert len(pdf) > 3000


def test_generate_pdf_demo_and_low_confidence_without_image() -> None:
    pdf = generate_assessment_pdf(
        _sample_record(is_demo=True, is_low_conf=True),
        image_bytes=None,
    )
    assert isinstance(pdf, bytes)
    assert pdf.startswith(b"%PDF-")
    assert len(pdf) > 2000


def test_generate_pdf_with_annotated_image_and_zones() -> None:
    zones = [
        {
            "zone_id": 1,
            "label": "Crack / Fracture Cluster",
            "distress_score": 82.4,
            "area_pct": 11.2,
            "description": "Sharp diagonal fissures near upper corner.",
        },
        {
            "zone_id": 2,
            "label": "Debris / Rubble Texture",
            "distress_score": 74.1,
            "area_pct": 14.8,
            "description": "Irregular rubble scatter along base.",
        },
    ]
    pdf = generate_assessment_pdf(
        _sample_record(is_demo=False),
        image_bytes=_jpeg_bytes(),
        annotated_image_bytes=_jpeg_bytes(),
        detected_zones=zones,
    )
    assert isinstance(pdf, bytes)
    assert pdf.startswith(b"%PDF-")
    assert len(pdf) > 5000
