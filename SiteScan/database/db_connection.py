"""SQLite database connection and schema management for SiteScan."""

from __future__ import annotations

import logging
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Generator, Optional

from config import DB_PATH

logger = logging.getLogger(__name__)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS assessments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    assessment_code TEXT UNIQUE NOT NULL,
    image_filename TEXT NOT NULL,
    stored_image_path TEXT,
    image_width INTEGER,
    image_height INTEGER,
    image_format TEXT,
    file_size_kb REAL,
    disaster_type TEXT NOT NULL DEFAULT 'Other / Unknown',
    location_label TEXT NOT NULL DEFAULT '',
    notes TEXT NOT NULL DEFAULT '',
    predicted_class TEXT NOT NULL,
    confidence_score REAL NOT NULL,
    class_probabilities_json TEXT NOT NULL,
    damage_severity TEXT NOT NULL,
    inspection_priority TEXT NOT NULL,
    priority_rank INTEGER NOT NULL,
    recommended_action TEXT NOT NULL,
    inspection_status TEXT NOT NULL DEFAULT 'Pending',
    is_low_confidence INTEGER NOT NULL DEFAULT 0,
    is_demo INTEGER NOT NULL DEFAULT 0,
    model_name TEXT NOT NULL DEFAULT '',
    inference_time_ms REAL,
    assessment_date TEXT NOT NULL,
    assessment_time TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    inspector_notes TEXT NOT NULL DEFAULT '',
    latitude REAL,
    longitude REAL,
    flagged_area_pct REAL DEFAULT 0.0,
    zone_count INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS status_audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    assessment_id INTEGER NOT NULL,
    old_status TEXT,
    new_status TEXT NOT NULL,
    note TEXT NOT NULL DEFAULT '',
    changed_at TEXT NOT NULL,
    FOREIGN KEY (assessment_id) REFERENCES assessments (id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_assessments_class ON assessments (predicted_class);
CREATE INDEX IF NOT EXISTS idx_assessments_priority ON assessments (priority_rank DESC, confidence_score DESC);
CREATE INDEX IF NOT EXISTS idx_assessments_status ON assessments (inspection_status);
CREATE INDEX IF NOT EXISTS idx_assessments_date ON assessments (assessment_date);
CREATE INDEX IF NOT EXISTS idx_assessments_demo ON assessments (is_demo);
CREATE INDEX IF NOT EXISTS idx_audit_assessment ON status_audit_log (assessment_id);
"""


def get_connection(db_path: Optional[Path | str] = None) -> sqlite3.Connection:
    """Create and configure a SQLite connection."""
    target = Path(db_path) if db_path is not None else DB_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), timeout=15.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    return conn


@contextmanager
def db_session(
    db_path: Optional[Path | str] = None,
) -> Generator[sqlite3.Connection, None, None]:
    """Context manager providing a transactional SQLite connection."""
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except sqlite3.Error as exc:
        conn.rollback()
        logger.exception("SQLite transaction failed: %s", exc)
        raise
    finally:
        conn.close()


_MIGRATION_COLUMNS = (
    ("latitude", "REAL"),
    ("longitude", "REAL"),
    ("flagged_area_pct", "REAL DEFAULT 0.0"),
    ("zone_count", "INTEGER DEFAULT 0"),
)


def init_database(db_path: Optional[Path | str] = None) -> Path:
    """Initialize all required SiteScan tables, indexes, and additive migrations."""
    target = Path(db_path) if db_path is not None else DB_PATH
    with db_session(target) as conn:
        conn.executescript(SCHEMA_SQL)
        existing_cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(assessments);").fetchall()
        }
        for col_name, col_type in _MIGRATION_COLUMNS:
            if col_name not in existing_cols:
                conn.execute(
                    f"ALTER TABLE assessments ADD COLUMN {col_name} {col_type};"
                )
    return target
