"""Central configuration for the SiteScan application."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

# ---------------------------------------------------------------------------
# Project Paths
# ---------------------------------------------------------------------------
BASE_DIR: Path = Path(__file__).resolve().parent
DATA_DIR: Path = BASE_DIR / "data"
UPLOADS_DIR: Path = DATA_DIR / "uploads"
SAMPLE_IMAGES_DIR: Path = DATA_DIR / "sample_images"
DB_PATH: Path = DATA_DIR / "sitescan.db"

MODEL_DIR: Path = BASE_DIR / "model" / "saved_model"
DEFAULT_MODEL_PATH: Path = MODEL_DIR / "sitescan_mobilenetv2.keras"
FALLBACK_MODEL_PATHS: Tuple[Path, ...] = (
    MODEL_DIR / "sitescan_mobilenetv2.keras",
    MODEL_DIR / "sitescan_mobilenetv2.h5",
    MODEL_DIR / "sitescan_cnn.keras",
    MODEL_DIR / "sitescan_cnn.h5",
)
MODEL_METADATA_PATH: Path = MODEL_DIR / "model_metadata.json"
EVALUATION_REPORT_PATH: Path = MODEL_DIR / "evaluation_report.json"
TRAINING_HISTORY_PATH: Path = MODEL_DIR / "training_history.json"
CONFUSION_MATRIX_PATH: Path = MODEL_DIR / "confusion_matrix.json"

ASSETS_DIR: Path = BASE_DIR / "assets" / "images"

# Ensure runtime directories exist
for _dir in (DATA_DIR, UPLOADS_DIR, SAMPLE_IMAGES_DIR, MODEL_DIR, ASSETS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Application Metadata
# ---------------------------------------------------------------------------
APP_NAME: str = "SiteScan"
APP_TAGLINE: str = "AI-Powered Post-Disaster Building Damage Assessment"
APP_FULL_TITLE: str = (
    "SiteScan – AI-Powered Post-Disaster Building Damage Assessment "
    "and Emergency Response Prioritization System"
)
APP_VERSION: str = "1.0.0"

# ---------------------------------------------------------------------------
# Theme Colors (Disaster Management Palette)
# ---------------------------------------------------------------------------
THEME: Dict[str, str] = {
    "navy": "#0F172A",
    "navy_light": "#1E293B",
    "navy_muted": "#334155",
    "bg": "#F8FAFC",
    "card": "#FFFFFF",
    "border": "#E2E8F0",
    "text": "#0F172A",
    "text_muted": "#475569",
    "accent": "#F97316",
    "accent_dark": "#EA580C",
    "green": "#16A34A",
    "yellow": "#EAB308",
    "orange": "#F97316",
    "red": "#DC2626",
    "blue": "#2563EB",
}

# ---------------------------------------------------------------------------
# Damage Classification Definitions
# ---------------------------------------------------------------------------
DAMAGE_CLASSES: List[str] = [
    "No Damage",
    "Minor Damage",
    "Major Damage",
    "Destroyed",
]

# Canonical folder slugs for training dataset organization
CLASS_FOLDER_SLUGS: Dict[str, str] = {
    "No Damage": "no_damage",
    "Minor Damage": "minor_damage",
    "Major Damage": "major_damage",
    "Destroyed": "destroyed",
}

SLUG_TO_CLASS: Dict[str, str] = {v: k for k, v in CLASS_FOLDER_SLUGS.items()}

# xBD (xView2) official label mapping
# Reference: https://xview2.org/dataset
XBD_LABEL_MAP: Dict[str, str] = {
    "no-damage": "No Damage",
    "minor-damage": "Minor Damage",
    "major-damage": "Major Damage",
    "destroyed": "Destroyed",
    # "un-classified" is intentionally excluded from supervised training
}

DAMAGE_INFO: Dict[str, Dict[str, object]] = {
    "No Damage": {
        "index": 0,
        "slug": "no_damage",
        "color": "#16A34A",
        "bg_color": "#DCFCE7",
        "border_color": "#86EFAC",
        "text_color": "#166534",
        "severity": "None / Minimal",
        "priority": "Low Priority",
        "priority_rank": 1,
        "badge_icon": "🟢",
        "description": (
            "No significant visible structural or envelope damage detected in the "
            "submitted exterior image. Building appears visually intact."
        ),
        "recommended_action": (
            "Routine monitoring. Schedule standard post-event visual check as "
            "resources permit and log any resident-reported interior issues."
        ),
        "inspection_window": "Within 30 days (routine check)",
        "occupancy_guidance": "Visually intact — monitor for hidden issues",
        "safety_checklist": [
            "Walk around the exterior perimeter to confirm no loose roof tiles or debris.",
            "Check interior ceilings and walls for hairline cracks or water stains over the next week.",
            "Verify gas, water, and electrical lines show no odors, leaks, or flickering.",
            "Keep dated baseline photos for future disaster comparison or insurance records.",
        ],
    },
    "Minor Damage": {
        "index": 1,
        "slug": "minor_damage",
        "color": "#EAB308",
        "bg_color": "#FEF9C3",
        "border_color": "#FDE047",
        "text_color": "#854D0E",
        "severity": "Minor",
        "priority": "Normal Priority",
        "priority_rank": 2,
        "badge_icon": "🟡",
        "description": (
            "Minor visible damage such as superficial facade cracking, light "
            "roofing loss, broken glazing, or small non-structural debris impact."
        ),
        "recommended_action": (
            "Normal inspection. Assign a qualified field inspector during standard "
            "post-disaster rounds to verify envelope integrity and serviceability."
        ),
        "inspection_window": "Within 7 days",
        "occupancy_guidance": "Use caution near damaged glass, eaves, or cracks",
        "safety_checklist": [
            "Photograph all cracked walls, broken windows, and roof damage from multiple angles.",
            "Rope off or clear sharp glass, fallen plaster, and loose exterior trim.",
            "Watch for widening cracks, sticking doors/windows, or new floor slopes.",
            "Submit this SiteScan PDF report to your local inspector or insurer for follow-up.",
        ],
    },
    "Major Damage": {
        "index": 2,
        "slug": "major_damage",
        "color": "#F97316",
        "bg_color": "#FFEDD5",
        "border_color": "#FDBA74",
        "text_color": "#9A3412",
        "severity": "Major",
        "priority": "High Priority",
        "priority_rank": 3,
        "badge_icon": "🟠",
        "description": (
            "Substantial visible structural distress such as partial wall or roof "
            "collapse, severe cracking, foundation shifting, or heavy debris impact."
        ),
        "recommended_action": (
            "High-priority professional inspection. Restrict occupancy pending "
            "on-site evaluation by a licensed structural engineer and cordon off "
            "adjacent hazard zones."
        ),
        "inspection_window": "Within 24–48 hours",
        "occupancy_guidance": "RESTRICT ACCESS — pending licensed engineer review",
        "safety_checklist": [
            "Do NOT occupy or re-enter the structure until a licensed structural engineer inspects it.",
            "Establish a clear safety perimeter away from leaning walls, overhangs, or falling masonry.",
            "If you smell gas or hear hissing, evacuate immediately and contact emergency utilities.",
            "Share the SiteScan assessment ID, location, and annotated PDF with emergency authorities.",
            "Monitor for aftershocks or heavy rain that could worsen partial structural failure.",
        ],
    },
    "Destroyed": {
        "index": 3,
        "slug": "destroyed",
        "color": "#DC2626",
        "bg_color": "#FEE2E2",
        "border_color": "#FCA5A5",
        "text_color": "#991B1B",
        "severity": "Critical / Destroyed",
        "priority": "Urgent Priority",
        "priority_rank": 4,
        "badge_icon": "🔴",
        "description": (
            "Severe or total visible collapse, extreme structural failure, or "
            "near-complete loss of the building envelope."
        ),
        "recommended_action": (
            "Urgent emergency assessment. Dispatch emergency response and urban "
            "search-and-rescue triage teams immediately, establish an exclusion "
            "perimeter, and prohibit all unauthorized entry."
        ),
        "inspection_window": "IMMEDIATE emergency response",
        "occupancy_guidance": "DO NOT ENTER — life-safety exclusion zone",
        "safety_checklist": [
            "Evacuate immediately and prohibit all unauthorized entry into or near the collapse zone.",
            "Call local emergency services / disaster response hotline if anyone may be trapped.",
            "Keep a safe exclusion perimeter at least 1.5× the building height away from unstable debris.",
            "Stay clear of downed power lines, ruptured gas mains, and flooded debris piles.",
            "Immediately escalate this record in the SiteScan Emergency Prioritization queue.",
        ],
    },
}

PRIORITY_LEVELS: List[str] = [
    "Urgent Priority",
    "High Priority",
    "Normal Priority",
    "Low Priority",
]

PRIORITY_COLORS: Dict[str, str] = {
    "Urgent Priority": "#DC2626",
    "High Priority": "#F97316",
    "Normal Priority": "#EAB308",
    "Low Priority": "#16A34A",
}

INSPECTION_STATUSES: List[str] = [
    "Pending",
    "In Progress",
    "Inspected",
    "Escalated",
    "Closed",
]

STATUS_COLORS: Dict[str, str] = {
    "Pending": "#F97316",
    "In Progress": "#2563EB",
    "Inspected": "#16A34A",
    "Escalated": "#DC2626",
    "Closed": "#64748B",
}

DISASTER_TYPES: List[str] = [
    "Earthquake",
    "Flood",
    "Storm / Hurricane",
    "Wildfire",
    "Landslide",
    "Other / Unknown",
]

# ---------------------------------------------------------------------------
# Image Upload & Model Inference Parameters
# ---------------------------------------------------------------------------
ALLOWED_EXTENSIONS: Tuple[str, ...] = (".jpg", ".jpeg", ".png")
MAX_FILE_SIZE_MB: int = 15
MAX_FILE_SIZE_BYTES: int = MAX_FILE_SIZE_MB * 1024 * 1024
MIN_IMAGE_DIM: int = 32
IMG_SIZE: Tuple[int, int] = (224, 224)
LOW_CONFIDENCE_THRESHOLD: float = 55.0  # percentage (0 - 100)

# ---------------------------------------------------------------------------
# Mandatory Disclaimers
# ---------------------------------------------------------------------------
SAFETY_DISCLAIMER: str = (
    "IMPORTANT SAFETY DISCLAIMER: AI predictions generated by SiteScan are "
    "preliminary visual assessments based solely on submitted imagery and "
    "cannot certify structural safety, habitability, or engineering integrity. "
    "All damaged or potentially unsafe structures must be inspected on-site "
    "by licensed structural engineers and authorized emergency management personnel "
    "before entry, repair, or re-occupancy."
)

DEMO_MODE_NOTICE: str = (
    "DEMO / UNTRAINED PREVIEW MODE: No trained TensorFlow/Keras model file was "
    "found in model/saved_model/. Predictions shown in this mode use a "
    "deterministic OpenCV visual-feature heuristic (edge density, shadow/debris "
    "ratio, texture roughness, and gradient irregularity) strictly for system "
    "demonstration. They are NOT trained AI model predictions and MUST NOT be "
    "used for real disaster decisions. Train a real MobileNetV2 or CNN model "
    "using training/train.py to enable genuine AI classification."
)

# ---------------------------------------------------------------------------
# Navigation
# ---------------------------------------------------------------------------
NAV_PAGES: List[str] = [
    "Dashboard",
    "Analyze Building",
    "Emergency Prioritization",
    "Assessment History",
    "Analytics",
    "About Project",
]
