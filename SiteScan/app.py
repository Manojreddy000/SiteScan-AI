"""SiteScan – Main Streamlit Application Entrypoint."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import streamlit as st

# Ensure project root is on sys.path for reliable module imports
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from components.sidebar import render_sidebar  # noqa: E402
from components.styles import inject_global_styles  # noqa: E402
from config import APP_NAME, APP_TAGLINE  # noqa: E402
from database.db_connection import init_database  # noqa: E402
from database.db_operations import get_dashboard_summary  # noqa: E402
from model.predict import DamagePredictor  # noqa: E402
from pages.about import render_about_page  # noqa: E402
from pages.analytics import render_analytics_page  # noqa: E402
from pages.analyze_building import render_analyze_building_page  # noqa: E402
from pages.assessment_history import render_assessment_history_page  # noqa: E402
from pages.dashboard import render_dashboard_page  # noqa: E402
from pages.emergency_priority import render_emergency_priority_page  # noqa: E402


st.set_page_config(
    page_title=f"{APP_NAME} – {APP_TAGLINE}",
    page_icon="🏗️",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner=False)
def get_predictor() -> DamagePredictor:
    """Instantiate and cache the DamagePredictor across Streamlit reruns."""
    return DamagePredictor(allow_demo_fallback=True)


def main() -> None:
    inject_global_styles()
    init_database()

    predictor = get_predictor()
    model_status = predictor.status_summary
    db_summary = get_dashboard_summary()

    selected_page = render_sidebar(model_status=model_status, db_summary=db_summary)

    if selected_page == "Dashboard":
        render_dashboard_page(predictor=predictor, model_status=model_status)
    elif selected_page == "Analyze Building":
        render_analyze_building_page(predictor=predictor, model_status=model_status)
    elif selected_page == "Emergency Prioritization":
        render_emergency_priority_page(model_status=model_status)
    elif selected_page == "Assessment History":
        render_assessment_history_page(model_status=model_status)
    elif selected_page == "Analytics":
        render_analytics_page(model_status=model_status)
    elif selected_page == "About Project":
        render_about_page(model_status=model_status)
    else:
        render_dashboard_page(predictor=predictor, model_status=model_status)


if __name__ == "__main__":
    main()
