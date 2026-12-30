"""Unit tests for SiteScan SQLite database connection and operations."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from database.db_connection import init_database  # noqa: E402
from database.db_operations import (  # noqa: E402
    create_assessment,
    delete_assessment,
    delete_demo_assessments,
    get_assessment_by_code,
    get_assessment_by_id,
    get_dashboard_summary,
    get_status_audit_log,
    list_assessments,
    update_inspection_status,
)


@pytest.fixture()
def temp_db(tmp_path: Path) -> Path:
    db_file = tmp_path / "test_sitescan.db"
    init_database(db_file)
    return db_file


def _sample_probs(target: str) -> dict:
    probs = {
        "No Damage": 5.0,
        "Minor Damage": 5.0,
        "Major Damage": 5.0,
        "Destroyed": 5.0,
    }
    probs[target] = 85.0
    return probs


def test_init_and_empty_summary(temp_db: Path) -> None:
    summary = get_dashboard_summary(db_path=temp_db)
    assert summary["total"] == 0
    assert summary["no_damage"] == 0
    assert summary["destroyed"] == 0
    assert summary["high_priority_active"] == 0


def test_create_and_fetch_assessment(temp_db: Path) -> None:
    rec = create_assessment(
        image_filename="bldg_001.jpg",
        predicted_class="Major Damage",
        confidence_score=84.6,
        class_probabilities=_sample_probs("Major Damage"),
        image_width=640,
        image_height=480,
        image_format="JPEG",
        file_size_kb=128.4,
        disaster_type="Earthquake",
        location_label="Zone 3 Block B",
        is_demo=False,
        model_name="SiteScan MOBILENETV2",
        db_path=temp_db,
    )
    assert rec["id"] is not None
    assert rec["assessment_code"].startswith("SS-")
    assert rec["inspection_priority"] == "High Priority"
    assert rec["priority_rank"] == 3
    assert rec["inspection_status"] == "Pending"
    assert rec["is_demo"] is False

    fetched = get_assessment_by_id(rec["id"], db_path=temp_db)
    assert fetched is not None
    assert fetched["assessment_code"] == rec["assessment_code"]

    fetched_code = get_assessment_by_code(rec["assessment_code"], db_path=temp_db)
    assert fetched_code is not None
    assert fetched_code["class_probabilities"]["Major Damage"] == 85.0


def test_unique_sequential_codes_and_priority_sorting(temp_db: Path) -> None:
    r1 = create_assessment(
        image_filename="a.jpg",
        predicted_class="No Damage",
        confidence_score=91.0,
        class_probabilities=_sample_probs("No Damage"),
        assessment_date="2026-12-30",
        assessment_time="10:00:00",
        db_path=temp_db,
    )
    r2 = create_assessment(
        image_filename="b.jpg",
        predicted_class="Destroyed",
        confidence_score=88.0,
        class_probabilities=_sample_probs("Destroyed"),
        assessment_date="2026-12-30",
        assessment_time="10:01:00",
        is_demo=True,
        db_path=temp_db,
    )
    r3 = create_assessment(
        image_filename="c.jpg",
        predicted_class="Minor Damage",
        confidence_score=77.0,
        class_probabilities=_sample_probs("Minor Damage"),
        assessment_date="2026-12-30",
        assessment_time="10:02:00",
        db_path=temp_db,
    )
    assert r1["assessment_code"] == "SS-20261230-0001"
    assert r2["assessment_code"] == "SS-20261230-0002"
    assert r3["assessment_code"] == "SS-20261230-0003"

    prioritized = list_assessments(order_by="priority", db_path=temp_db)
    assert [r["predicted_class"] for r in prioritized] == [
        "Destroyed",
        "Minor Damage",
        "No Damage",
    ]

    ai_only = list_assessments(mode_filter="ai", db_path=temp_db)
    assert len(ai_only) == 2

    demo_only = list_assessments(mode_filter="demo", db_path=temp_db)
    assert len(demo_only) == 1

    searched = list_assessments(search="b.jpg", db_path=temp_db)
    assert len(searched) == 1 and searched[0]["id"] == r2["id"]


def test_status_update_and_audit_log(temp_db: Path) -> None:
    rec = create_assessment(
        image_filename="critical.png",
        predicted_class="Destroyed",
        confidence_score=92.5,
        class_probabilities=_sample_probs("Destroyed"),
        db_path=temp_db,
    )
    ok = update_inspection_status(
        rec["id"],
        new_status="In Progress",
        inspector_notes="Structural team dispatched.",
        db_path=temp_db,
    )
    assert ok is True
    updated = get_assessment_by_id(rec["id"], db_path=temp_db)
    assert updated["inspection_status"] == "In Progress"
    assert updated["inspector_notes"] == "Structural team dispatched."

    audit = get_status_audit_log(rec["id"], db_path=temp_db)
    assert len(audit) == 2
    assert audit[0]["new_status"] == "In Progress"
    assert audit[0]["old_status"] == "Pending"


def test_dashboard_summary_and_deletions(temp_db: Path) -> None:
    r_ai = create_assessment(
        image_filename="ai_case.jpg",
        predicted_class="Major Damage",
        confidence_score=80.0,
        class_probabilities=_sample_probs("Major Damage"),
        is_demo=False,
        db_path=temp_db,
    )
    create_assessment(
        image_filename="demo_case.png",
        predicted_class="Destroyed",
        confidence_score=65.0,
        class_probabilities=_sample_probs("Destroyed"),
        is_demo=True,
        db_path=temp_db,
    )

    summary = get_dashboard_summary(db_path=temp_db)
    assert summary["total"] == 2
    assert summary["ai_count"] == 1
    assert summary["demo_count"] == 1
    assert summary["high_priority_active"] == 2

    removed_demo = delete_demo_assessments(db_path=temp_db)
    assert removed_demo == 1
    assert get_dashboard_summary(db_path=temp_db)["total"] == 1

    assert delete_assessment(r_ai["id"], db_path=temp_db) is True
    assert get_dashboard_summary(db_path=temp_db)["total"] == 0


def test_invalid_inputs_raise_value_error(temp_db: Path) -> None:
    with pytest.raises(ValueError):
        create_assessment(
            image_filename="x.jpg",
            predicted_class="NotAClass",
            confidence_score=50.0,
            class_probabilities={},
            db_path=temp_db,
        )
    with pytest.raises(ValueError):
        create_assessment(
            image_filename="x.jpg",
            predicted_class="No Damage",
            confidence_score=140.0,
            class_probabilities={},
            db_path=temp_db,
        )
