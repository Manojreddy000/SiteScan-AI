"""CRUD, analytics, and audit-log operations for the SiteScan SQLite database."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from config import DAMAGE_CLASSES, DAMAGE_INFO, INSPECTION_STATUSES
from database.db_connection import db_session, init_database


class DatabaseError(RuntimeError):
    """Domain-specific exception raised on database operation failure."""


def _now_parts() -> Tuple[str, str, str]:
    """Return (date YYYY-MM-DD, time HH:MM:SS, iso timestamp)."""
    now = datetime.now()
    return (
        now.strftime("%Y-%m-%d"),
        now.strftime("%H:%M:%S"),
        now.isoformat(timespec="seconds"),
    )


def _generate_assessment_code(conn: sqlite3.Connection, date_str: str) -> str:
    """Generate a unique human-readable code like SS-20261230-0001."""
    compact_date = date_str.replace("-", "")
    prefix = f"SS-{compact_date}-"
    row = conn.execute(
        "SELECT assessment_code FROM assessments "
        "WHERE assessment_code LIKE ? ORDER BY id DESC LIMIT 1",
        (f"{prefix}%",),
    ).fetchone()
    if row and row["assessment_code"]:
        try:
            last_seq = int(str(row["assessment_code"]).split("-")[-1])
            next_seq = last_seq + 1
        except ValueError:
            next_seq = 1
    else:
        next_seq = 1
    return f"{prefix}{next_seq:04d}"


def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
    """Convert a sqlite3.Row into a clean dict with parsed probabilities."""
    record = dict(row)
    raw_probs = record.get("class_probabilities_json") or "{}"
    try:
        record["class_probabilities"] = json.loads(raw_probs)
    except json.JSONDecodeError:
        record["class_probabilities"] = {}
    record["is_low_confidence"] = bool(record.get("is_low_confidence", 0))
    record["is_demo"] = bool(record.get("is_demo", 0))
    return record


def create_assessment(
    *,
    image_filename: str,
    predicted_class: str,
    confidence_score: float,
    class_probabilities: Dict[str, float],
    stored_image_path: Optional[str] = None,
    image_width: Optional[int] = None,
    image_height: Optional[int] = None,
    image_format: Optional[str] = None,
    file_size_kb: Optional[float] = None,
    disaster_type: str = "Other / Unknown",
    location_label: str = "",
    notes: str = "",
    is_low_confidence: bool = False,
    is_demo: bool = False,
    model_name: str = "",
    inference_time_ms: Optional[float] = None,
    assessment_date: Optional[str] = None,
    assessment_time: Optional[str] = None,
    inspection_status: str = "Pending",
    latitude: Optional[float] = None,
    longitude: Optional[float] = None,
    flagged_area_pct: float = 0.0,
    zone_count: int = 0,
    db_path: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Insert a new building damage assessment and return the saved record."""
    if predicted_class not in DAMAGE_INFO:
        raise ValueError(f"Invalid predicted_class: {predicted_class!r}")
    if inspection_status not in INSPECTION_STATUSES:
        raise ValueError(f"Invalid inspection_status: {inspection_status!r}")
    if not (0.0 <= float(confidence_score) <= 100.0):
        raise ValueError(
            f"confidence_score must be in [0, 100], got {confidence_score!r}"
        )

    info = DAMAGE_INFO[predicted_class]
    now_date, now_time, iso_ts = _now_parts()
    date_val = assessment_date or now_date
    time_val = assessment_time or now_time
    created_at = f"{date_val}T{time_val}" if (assessment_date or assessment_time) else iso_ts

    init_database(db_path)
    try:
        with db_session(db_path) as conn:
            code = _generate_assessment_code(conn, date_val)
            cursor = conn.execute(
                """
                INSERT INTO assessments (
                    assessment_code, image_filename, stored_image_path,
                    image_width, image_height, image_format, file_size_kb,
                    disaster_type, location_label, notes,
                    predicted_class, confidence_score, class_probabilities_json,
                    damage_severity, inspection_priority, priority_rank,
                    recommended_action, inspection_status,
                    is_low_confidence, is_demo, model_name, inference_time_ms,
                    assessment_date, assessment_time, created_at, updated_at,
                    inspector_notes, latitude, longitude, flagged_area_pct, zone_count
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
                """,
                (
                    code,
                    image_filename.strip() or "uploaded_image.jpg",
                    str(stored_image_path) if stored_image_path else None,
                    image_width,
                    image_height,
                    image_format,
                    round(float(file_size_kb), 2) if file_size_kb is not None else None,
                    disaster_type or "Other / Unknown",
                    location_label.strip(),
                    notes.strip(),
                    predicted_class,
                    round(float(confidence_score), 2),
                    json.dumps(class_probabilities),
                    str(info["severity"]),
                    str(info["priority"]),
                    int(info["priority_rank"]),
                    str(info["recommended_action"]),
                    inspection_status,
                    1 if is_low_confidence else 0,
                    1 if is_demo else 0,
                    model_name.strip(),
                    round(float(inference_time_ms), 2)
                    if inference_time_ms is not None
                    else None,
                    date_val,
                    time_val,
                    created_at,
                    created_at,
                    "",
                    round(float(latitude), 6) if latitude is not None else None,
                    round(float(longitude), 6) if longitude is not None else None,
                    round(float(flagged_area_pct), 2),
                    int(zone_count),
                ),
            )
            assessment_id = cursor.lastrowid
            conn.execute(
                """
                INSERT INTO status_audit_log (assessment_id, old_status, new_status, note, changed_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    assessment_id,
                    None,
                    inspection_status,
                    "Initial assessment recorded"
                    + (" (Demo Preview Mode)" if is_demo else ""),
                    created_at,
                ),
            )
            row = conn.execute(
                "SELECT * FROM assessments WHERE id = ?", (assessment_id,)
            ).fetchone()
            return _row_to_dict(row)
    except sqlite3.Error as exc:
        raise DatabaseError(f"Failed to save assessment: {exc}") from exc


def get_assessment_by_id(
    assessment_id: int,
    db_path: Optional[Path | str] = None,
) -> Optional[Dict[str, Any]]:
    """Fetch a single assessment record by primary key ID."""
    init_database(db_path)
    try:
        with db_session(db_path) as conn:
            row = conn.execute(
                "SELECT * FROM assessments WHERE id = ?", (int(assessment_id),)
            ).fetchone()
            return _row_to_dict(row) if row else None
    except sqlite3.Error as exc:
        raise DatabaseError(f"Failed to fetch assessment {assessment_id}: {exc}") from exc


def get_assessment_by_code(
    assessment_code: str,
    db_path: Optional[Path | str] = None,
) -> Optional[Dict[str, Any]]:
    """Fetch a single assessment record by its unique assessment_code."""
    init_database(db_path)
    try:
        with db_session(db_path) as conn:
            row = conn.execute(
                "SELECT * FROM assessments WHERE assessment_code = ?",
                (assessment_code.strip(),),
            ).fetchone()
            return _row_to_dict(row) if row else None
    except sqlite3.Error as exc:
        raise DatabaseError(
            f"Failed to fetch assessment {assessment_code}: {exc}"
        ) from exc


def list_assessments(
    *,
    search: str = "",
    predicted_class: Optional[str] = None,
    priority: Optional[str] = None,
    status: Optional[str] = None,
    disaster_type: Optional[str] = None,
    mode_filter: Optional[str] = None,  # "all", "ai", "demo"
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    order_by: str = "recent",  # "recent", "priority", "confidence_desc", "confidence_asc"
    limit: Optional[int] = None,
    db_path: Optional[Path | str] = None,
) -> List[Dict[str, Any]]:
    """Query assessments with flexible search, filtering, and sorting."""
    init_database(db_path)
    clauses: List[str] = []
    params: List[Any] = []

    if search and search.strip():
        like = f"%{search.strip()}%"
        clauses.append(
            "(assessment_code LIKE ? OR image_filename LIKE ? OR location_label LIKE ? "
            "OR disaster_type LIKE ? OR notes LIKE ? OR inspector_notes LIKE ?)"
        )
        params.extend([like, like, like, like, like, like])

    if predicted_class and predicted_class != "All":
        clauses.append("predicted_class = ?")
        params.append(predicted_class)

    if priority and priority != "All":
        clauses.append("inspection_priority = ?")
        params.append(priority)

    if status and status != "All":
        clauses.append("inspection_status = ?")
        params.append(status)

    if disaster_type and disaster_type != "All":
        clauses.append("disaster_type = ?")
        params.append(disaster_type)

    if mode_filter == "ai":
        clauses.append("is_demo = 0")
    elif mode_filter == "demo":
        clauses.append("is_demo = 1")

    if date_from:
        clauses.append("assessment_date >= ?")
        params.append(str(date_from))

    if date_to:
        clauses.append("assessment_date <= ?")
        params.append(str(date_to))

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

    order_map = {
        "recent": "created_at DESC, id DESC",
        "priority": "priority_rank DESC, confidence_score DESC, created_at DESC",
        "confidence_desc": "confidence_score DESC, priority_rank DESC",
        "confidence_asc": "confidence_score ASC, priority_rank DESC",
        "oldest": "created_at ASC, id ASC",
    }
    order_sql = order_map.get(order_by, order_map["recent"])
    limit_sql = f"LIMIT {int(limit)}" if limit is not None and limit > 0 else ""

    query = f"SELECT * FROM assessments {where_sql} ORDER BY {order_sql} {limit_sql}"
    try:
        with db_session(db_path) as conn:
            rows = conn.execute(query, params).fetchall()
            return [_row_to_dict(r) for r in rows]
    except sqlite3.Error as exc:
        raise DatabaseError(f"Failed to list assessments: {exc}") from exc


def update_inspection_status(
    assessment_id: int,
    new_status: str,
    inspector_notes: Optional[str] = None,
    audit_note: str = "",
    db_path: Optional[Path | str] = None,
) -> bool:
    """Update inspection status (and optional inspector notes) with audit logging."""
    if new_status not in INSPECTION_STATUSES:
        raise ValueError(f"Invalid inspection status: {new_status!r}")

    init_database(db_path)
    _, _, iso_ts = _now_parts()
    try:
        with db_session(db_path) as conn:
            existing = conn.execute(
                "SELECT inspection_status, inspector_notes FROM assessments WHERE id = ?",
                (int(assessment_id),),
            ).fetchone()
            if not existing:
                return False

            old_status = existing["inspection_status"]
            updated_notes = (
                inspector_notes.strip()
                if inspector_notes is not None
                else existing["inspector_notes"]
            )
            conn.execute(
                """
                UPDATE assessments
                SET inspection_status = ?, inspector_notes = ?, updated_at = ?
                WHERE id = ?
                """,
                (new_status, updated_notes, iso_ts, int(assessment_id)),
            )
            note_text = audit_note.strip()
            if not note_text:
                if old_status != new_status:
                    note_text = f"Status changed from {old_status} to {new_status}"
                else:
                    note_text = "Inspector notes updated"
            conn.execute(
                """
                INSERT INTO status_audit_log (assessment_id, old_status, new_status, note, changed_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (int(assessment_id), old_status, new_status, note_text, iso_ts),
            )
            return True
    except sqlite3.Error as exc:
        raise DatabaseError(
            f"Failed to update inspection status for {assessment_id}: {exc}"
        ) from exc


def get_status_audit_log(
    assessment_id: int,
    db_path: Optional[Path | str] = None,
) -> List[Dict[str, Any]]:
    """Return chronological audit log entries for a given assessment."""
    init_database(db_path)
    try:
        with db_session(db_path) as conn:
            rows = conn.execute(
                """
                SELECT * FROM status_audit_log
                WHERE assessment_id = ?
                ORDER BY id DESC
                """,
                (int(assessment_id),),
            ).fetchall()
            return [dict(r) for r in rows]
    except sqlite3.Error as exc:
        raise DatabaseError(f"Failed to load audit log: {exc}") from exc


def delete_assessment(
    assessment_id: int,
    delete_image_file: bool = False,
    db_path: Optional[Path | str] = None,
) -> bool:
    """Delete a single assessment record (and optionally its saved image copy)."""
    init_database(db_path)
    try:
        with db_session(db_path) as conn:
            row = conn.execute(
                "SELECT stored_image_path FROM assessments WHERE id = ?",
                (int(assessment_id),),
            ).fetchone()
            if not row:
                return False
            img_path = row["stored_image_path"]
            conn.execute("DELETE FROM assessments WHERE id = ?", (int(assessment_id),))
        if delete_image_file and img_path:
            p = Path(img_path)
            if p.exists() and p.is_file():
                try:
                    p.unlink()
                except OSError:
                    pass
        return True
    except sqlite3.Error as exc:
        raise DatabaseError(f"Failed to delete assessment {assessment_id}: {exc}") from exc


def delete_demo_assessments(
    delete_image_files: bool = False,
    db_path: Optional[Path | str] = None,
) -> int:
    """Remove all records flagged as is_demo=1 and return count removed."""
    init_database(db_path)
    try:
        with db_session(db_path) as conn:
            rows = conn.execute(
                "SELECT stored_image_path FROM assessments WHERE is_demo = 1"
            ).fetchall()
            cursor = conn.execute("DELETE FROM assessments WHERE is_demo = 1")
            deleted = cursor.rowcount
        if delete_image_files:
            for r in rows:
                p_str = r["stored_image_path"]
                if p_str:
                    p = Path(p_str)
                    # Only remove uploaded copies inside uploads/ (preserve sample_images/)
                    if p.exists() and "uploads" in p.parts:
                        try:
                            p.unlink()
                        except OSError:
                            pass
        return deleted
    except sqlite3.Error as exc:
        raise DatabaseError(f"Failed to remove demo assessments: {exc}") from exc


def get_dashboard_summary(
    mode_filter: Optional[str] = None,
    db_path: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Compute live aggregate statistics directly from SQLite."""
    init_database(db_path)
    where_sql = ""
    if mode_filter == "ai":
        where_sql = "WHERE is_demo = 0"
    elif mode_filter == "demo":
        where_sql = "WHERE is_demo = 1"

    try:
        with db_session(db_path) as conn:
            totals_row = conn.execute(
                f"""
                SELECT
                    COUNT(*) AS total,
                    SUM(CASE WHEN predicted_class = 'No Damage' THEN 1 ELSE 0 END) AS no_damage,
                    SUM(CASE WHEN predicted_class = 'Minor Damage' THEN 1 ELSE 0 END) AS minor_damage,
                    SUM(CASE WHEN predicted_class = 'Major Damage' THEN 1 ELSE 0 END) AS major_damage,
                    SUM(CASE WHEN predicted_class = 'Destroyed' THEN 1 ELSE 0 END) AS destroyed,
                    SUM(CASE WHEN priority_rank >= 3 THEN 1 ELSE 0 END) AS high_or_urgent_total,
                    SUM(CASE WHEN priority_rank >= 3 AND inspection_status IN ('Pending', 'In Progress', 'Escalated') THEN 1 ELSE 0 END) AS high_priority_active,
                    SUM(CASE WHEN is_demo = 1 THEN 1 ELSE 0 END) AS demo_count,
                    SUM(CASE WHEN is_demo = 0 THEN 1 ELSE 0 END) AS ai_count,
                    AVG(confidence_score) AS avg_confidence
                FROM assessments
                {where_sql}
                """
            ).fetchone()

            class_rows = conn.execute(
                f"""
                SELECT predicted_class, COUNT(*) AS cnt, AVG(confidence_score) AS avg_conf
                FROM assessments
                {where_sql}
                GROUP BY predicted_class
                """
            ).fetchall()

            priority_rows = conn.execute(
                f"""
                SELECT inspection_priority, COUNT(*) AS cnt
                FROM assessments
                {where_sql}
                GROUP BY inspection_priority
                """
            ).fetchall()

            status_rows = conn.execute(
                f"""
                SELECT inspection_status, COUNT(*) AS cnt
                FROM assessments
                {where_sql}
                GROUP BY inspection_status
                """
            ).fetchall()
    except sqlite3.Error as exc:
        raise DatabaseError(f"Failed to compute dashboard summary: {exc}") from exc

    class_counts = {c: 0 for c in DAMAGE_CLASSES}
    class_avg_conf = {c: 0.0 for c in DAMAGE_CLASSES}
    for r in class_rows:
        cls_name = r["predicted_class"]
        class_counts[cls_name] = int(r["cnt"])
        class_avg_conf[cls_name] = round(float(r["avg_conf"] or 0.0), 1)

    priority_counts = {r["inspection_priority"]: int(r["cnt"]) for r in priority_rows}
    status_counts = {r["inspection_status"]: int(r["cnt"]) for r in status_rows}

    return {
        "total": int(totals_row["total"] or 0),
        "no_damage": int(totals_row["no_damage"] or 0),
        "minor_damage": int(totals_row["minor_damage"] or 0),
        "major_damage": int(totals_row["major_damage"] or 0),
        "destroyed": int(totals_row["destroyed"] or 0),
        "high_or_urgent_total": int(totals_row["high_or_urgent_total"] or 0),
        "high_priority_active": int(totals_row["high_priority_active"] or 0),
        "demo_count": int(totals_row["demo_count"] or 0),
        "ai_count": int(totals_row["ai_count"] or 0),
        "avg_confidence": round(float(totals_row["avg_confidence"] or 0.0), 1),
        "class_counts": class_counts,
        "class_avg_conf": class_avg_conf,
        "priority_counts": priority_counts,
        "status_counts": status_counts,
    }


def assessments_to_dataframe(records: List[Dict[str, Any]]) -> pd.DataFrame:
    """Convert assessment record dicts into a clean Pandas DataFrame."""
    if not records:
        return pd.DataFrame(
            columns=[
                "id",
                "assessment_code",
                "image_filename",
                "disaster_type",
                "location_label",
                "predicted_class",
                "confidence_score",
                "damage_severity",
                "inspection_priority",
                "priority_rank",
                "inspection_status",
                "is_demo",
                "is_low_confidence",
                "model_name",
                "assessment_date",
                "assessment_time",
                "created_at",
                "recommended_action",
            ]
        )
    df = pd.DataFrame(records)
    return df
