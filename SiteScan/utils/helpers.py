"""General formatting and presentation helper utilities for SiteScan."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from config import (
    DAMAGE_INFO,
    EVALUATION_REPORT_PATH,
    INSPECTION_STATUSES,
    MODEL_METADATA_PATH,
    PRIORITY_COLORS,
    STATUS_COLORS,
    TRAINING_HISTORY_PATH,
)


def get_damage_meta(category: str) -> Dict[str, Any]:
    """Return color, priority, severity, and action metadata for a class label."""
    return DAMAGE_INFO.get(
        category,
        {
            "index": -1,
            "color": "#64748B",
            "bg_color": "#F1F5F9",
            "border_color": "#CBD5E1",
            "text_color": "#334155",
            "severity": "Unknown",
            "priority": "Normal Priority",
            "priority_rank": 2,
            "badge_icon": "⚪",
            "description": "Unrecognized classification category.",
            "recommended_action": "Perform manual visual review.",
        },
    )


def get_priority_color(priority: str) -> str:
    """Return hex color for a given inspection priority label."""
    return PRIORITY_COLORS.get(priority, "#64748B")


def get_status_color(status: str) -> str:
    """Return hex color for a given inspection status label."""
    return STATUS_COLORS.get(status, "#64748B")


def format_confidence(score: float) -> str:
    """Format a 0-100 confidence score cleanly."""
    return f"{float(score):.1f}%"


def format_file_size(size_kb: Optional[float]) -> str:
    """Format kilobytes into human-readable KB / MB text."""
    if size_kb is None:
        return "N/A"
    if size_kb >= 1024:
        return f"{size_kb / 1024:.2f} MB"
    return f"{size_kb:.1f} KB"


def load_json_if_exists(path: Path) -> Optional[Dict[str, Any]]:
    """Safely load a JSON file if it exists and is valid."""
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def load_model_artifacts() -> Dict[str, Optional[Dict[str, Any]]]:
    """Load optional training metadata, evaluation report, and history JSON."""
    return {
        "metadata": load_json_if_exists(MODEL_METADATA_PATH),
        "evaluation": load_json_if_exists(EVALUATION_REPORT_PATH),
        "history": load_json_if_exists(TRAINING_HISTORY_PATH),
    }


def make_status_badge_html(status: str) -> str:
    """Render an inline HTML status pill."""
    color = get_status_color(status)
    return (
        f'<span style="display:inline-block;padding:2px 10px;border-radius:999px;'
        f'background:{color}1A;color:{color};border:1px solid {color}44;'
        f'font-size:0.75rem;font-weight:600;white-space:nowrap;">{status}</span>'
    )


def make_damage_badge_html(category: str) -> str:
    """Render an inline HTML damage severity badge."""
    meta = get_damage_meta(category)
    return (
        f'<span style="display:inline-block;padding:2px 10px;border-radius:999px;'
        f'background:{meta["bg_color"]};color:{meta["text_color"]};'
        f'border:1px solid {meta["border_color"]};font-size:0.75rem;'
        f'font-weight:700;white-space:nowrap;">{category}</span>'
    )


def make_priority_badge_html(priority: str) -> str:
    """Render an inline HTML emergency priority badge."""
    color = get_priority_color(priority)
    return (
        f'<span style="display:inline-block;padding:2px 10px;border-radius:999px;'
        f'background:{color}1A;color:{color};border:1px solid {color}55;'
        f'font-size:0.75rem;font-weight:700;white-space:nowrap;">{priority}</span>'
    )


def allowed_statuses() -> List[str]:
    """Return ordered valid inspection statuses."""
    return list(INSPECTION_STATUSES)
