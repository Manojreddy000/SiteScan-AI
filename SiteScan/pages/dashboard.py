"""Module 1: Professional Executive Dashboard (100% SQLite-backed)."""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd
import streamlit as st

from components.charts import (
    make_affected_buildings_map,
    make_damage_bar_chart,
    make_damage_pie_chart,
    make_priority_bar_chart,
    make_status_bar_chart,
)
from components.dashboard_cards import (
    render_empty_state,
    render_kpi_card,
    render_model_status_banner,
    render_page_hero,
    render_safety_disclaimer,
    render_section_header,
)
from database.db_operations import (
    create_assessment,
    get_dashboard_summary,
    list_assessments,
)
from model.damage_locator import analyze_and_highlight_damage
from model.predict import DamagePredictor
from utils.image_utils import ensure_sample_illustrations, load_pil_image


def _load_sample_demo_records(predictor: DamagePredictor) -> int:
    """Explicitly insert 4 clearly-labeled synthetic sample records into SQLite."""
    sample_files = ensure_sample_illustrations()
    meta_examples = {
        "No Damage": ("Earthquake", "Sample Sector A - Building 101", 17.3920, 78.4780),
        "Minor Damage": ("Storm / Hurricane", "Sample Sector B - Clinic Annex", 17.3845, 78.4910),
        "Major Damage": ("Earthquake", "Sample Sector C - Block 4", 17.3760, 78.4820),
        "Destroyed": ("Landslide", "Sample Sector D - Warehouse 2", 17.3880, 78.5015),
    }
    inserted = 0
    for expected_label, img_path in sample_files.items():
        if not img_path.exists():
            continue
        raw_bytes = img_path.read_bytes()
        pil_img = load_pil_image(raw_bytes)
        result = predictor.predict(raw_bytes, force_demo=True)
        loc_res = analyze_and_highlight_damage(
            raw_bytes,
            predicted_class=result.predicted_class,
            sensitivity=0.55,
        )
        disaster_type, loc, lat, lon = meta_examples.get(
            expected_label, ("Other / Unknown", "Sample Site", None, None)
        )
        create_assessment(
            image_filename=img_path.name,
            predicted_class=result.predicted_class,
            confidence_score=result.confidence_score,
            class_probabilities=result.class_probabilities,
            stored_image_path=str(img_path),
            image_width=pil_img.size[0],
            image_height=pil_img.size[1],
            image_format="PNG",
            file_size_kb=len(raw_bytes) / 1024.0,
            disaster_type=disaster_type,
            location_label=loc,
            notes=(
                f"Synthetic illustration ({expected_label} reference diagram, sample pin coordinates) "
                "loaded via explicit demo button for UI exploration."
            ),
            is_low_confidence=result.is_low_confidence,
            is_demo=True,
            model_name=result.model_name,
            inference_time_ms=result.inference_time_ms,
            latitude=lat,
            longitude=lon,
            flagged_area_pct=loc_res.affected_area_pct,
            zone_count=len(loc_res.zones),
        )
        inserted += 1
    return inserted


def render_dashboard_page(predictor: DamagePredictor, model_status: Dict[str, Any]) -> None:
    """Render the SiteScan Dashboard sourced directly from SQLite."""
    render_page_hero(
        kicker="Command Center  •  Live SQLite Metrics",
        title="Post-Disaster Damage Assessment Dashboard",
        subtitle=(
            "Monitor analyzed buildings, damage severity distribution, "
            "emergency inspection priorities, and recent field triage history."
        ),
    )

    render_model_status_banner(model_status)

    # Filter toggle for data provenance
    raw_summary = get_dashboard_summary()
    mode_filter = "all"
    if raw_summary["ai_count"] > 0 and raw_summary["demo_count"] > 0:
        filter_choice = st.radio(
            "Data Source Scope",
            options=["All Records", "Trained AI Predictions Only", "Demo Preview Records Only"],
            horizontal=True,
            key="dash_scope_radio",
        )
        if filter_choice == "Trained AI Predictions Only":
            mode_filter = "ai"
        elif filter_choice == "Demo Preview Records Only":
            mode_filter = "demo"
    elif raw_summary["demo_count"] > 0:
        st.info(
            f"All {raw_summary['demo_count']} record(s) currently in the database are "
            "flagged as **Demo Preview** records (`is_demo = 1`), not trained AI predictions."
        )

    summary = raw_summary if mode_filter == "all" else get_dashboard_summary(mode_filter=mode_filter)

    # Top KPI Row
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    with c1:
        render_kpi_card(
            "Total Analyzed",
            summary["total"],
            f"Avg conf: {summary['avg_confidence']:.1f}%" if summary["total"] else "No records yet",
            "#0F172A",
        )
    with c2:
        render_kpi_card(
            "No Damage",
            summary["no_damage"],
            "Low priority",
            "#16A34A",
        )
    with c3:
        render_kpi_card(
            "Minor Damage",
            summary["minor_damage"],
            "Normal priority",
            "#EAB308",
        )
    with c4:
        render_kpi_card(
            "Major Damage",
            summary["major_damage"],
            "High priority",
            "#F97316",
        )
    with c5:
        render_kpi_card(
            "Destroyed",
            summary["destroyed"],
            "Urgent priority",
            "#DC2626",
        )
    with c6:
        render_kpi_card(
            "Active High/Urgent",
            summary["high_priority_active"],
            f"of {summary['high_or_urgent_total']} severe total",
            "#DC2626" if summary["high_priority_active"] > 0 else "#16A34A",
        )

    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)

    # Empty state handling (honest zero database on clean install)
    if summary["total"] == 0:
        render_empty_state(
            title="No Building Assessments Recorded Yet",
            message=(
                "Your SiteScan SQLite database is clean and ready. Upload building "
                "images on the Analyze Building page to generate real assessments, "
                "or explicitly load 4 synthetic architectural sample diagrams to "
                "preview the dashboard workflow."
            ),
            icon="🏗️",
        )
        bcol1, bcol2, _ = st.columns([1.2, 1.8, 2.0])
        with bcol1:
            if st.button("🛰️ Analyze Building Images", type="primary", use_container_width=True):
                st.session_state["nav_page"] = "Analyze Building"
                st.rerun()
        with bcol2:
            if st.button("🧪 Load 4 Synthetic Demo Samples", use_container_width=True):
                with st.spinner("Generating synthetic illustrations and running heuristic preview..."):
                    count = _load_sample_demo_records(predictor)
                st.success(f"Loaded {count} clearly-labeled demo sample records into SQLite.")
                st.rerun()
        render_safety_disclaimer()
        return

    # Row 1: Damage Distribution Charts
    ch1, ch2 = st.columns([1, 1.15])
    with ch1:
        st.plotly_chart(
            make_damage_pie_chart(summary["class_counts"]),
            use_container_width=True,
            key="dash_pie",
        )
    with ch2:
        st.plotly_chart(
            make_damage_bar_chart(summary["class_counts"]),
            use_container_width=True,
            key="dash_bar",
        )

    # Row 2: Priority & Status Breakdown
    ch3, ch4 = st.columns(2)
    with ch3:
        st.plotly_chart(
            make_priority_bar_chart(summary["priority_counts"]),
            use_container_width=True,
            key="dash_priority_bar",
        )
    with ch4:
        st.plotly_chart(
            make_status_bar_chart(summary["status_counts"]),
            use_container_width=True,
            key="dash_status_bar",
        )

    # Row 2b: Geolocated Affected Buildings Map (when GPS coords exist)
    all_for_map = list_assessments(
        mode_filter=mode_filter if mode_filter != "all" else None,
        order_by="priority",
    )
    if any(r.get("latitude") is not None and r.get("longitude") is not None for r in all_for_map):
        st.plotly_chart(
            make_affected_buildings_map(all_for_map, title="Geolocated Building Assessment Map"),
            width="stretch",
            key="dash_geo_map",
        )

    # Row 3: Recent Assessments Table
    st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
    render_section_header(
        "Recent Assessment History",
        "Latest 10 records retrieved live from the SQLite database.",
    )
    recent_records = list_assessments(
        mode_filter=mode_filter if mode_filter != "all" else None,
        order_by="recent",
        limit=10,
    )
    if recent_records:
        rows = []
        for r in recent_records:
            rows.append(
                {
                    "Assessment ID": r["assessment_code"],
                    "Image": r["image_filename"],
                    "Category": r["predicted_class"],
                    "Confidence (%)": round(float(r["confidence_score"]), 1),
                    "Priority": r["inspection_priority"],
                    "Status": r["inspection_status"],
                    "Mode": "Demo Heuristic" if r["is_demo"] else "AI Model",
                    "Date": r["assessment_date"],
                    "Time": r["assessment_time"],
                }
            )
        st.dataframe(
            pd.DataFrame(rows),
            use_container_width=True,
            hide_index=True,
        )

    q1, q2, q3, _ = st.columns([1.2, 1.3, 1.2, 2.0])
    with q1:
        if st.button("🛰️ New Analysis", type="primary", use_container_width=True):
            st.session_state["nav_page"] = "Analyze Building"
            st.rerun()
    with q2:
        if st.button("🚨 View Emergency Queue", use_container_width=True):
            st.session_state["nav_page"] = "Emergency Prioritization"
            st.rerun()
    with q3:
        if st.button("🗂️ Full History", use_container_width=True):
            st.session_state["nav_page"] = "Assessment History"
            st.rerun()

    render_safety_disclaimer()
