"""Module 5: Emergency Response Prioritization & Status Management."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import pandas as pd
import streamlit as st

from components.charts import make_affected_buildings_map, make_probability_bar_chart
from components.dashboard_cards import (
    render_empty_state,
    render_kpi_card,
    render_page_hero,
    render_safety_disclaimer,
)
from config import DAMAGE_CLASSES, INSPECTION_STATUSES, PRIORITY_LEVELS
from database.db_operations import list_assessments, update_inspection_status
from model.damage_locator import analyze_and_highlight_damage
from reports.report_generator import ReportGenerationError, generate_assessment_pdf
from utils.helpers import (
    get_damage_meta,
    make_damage_badge_html,
    make_priority_badge_html,
    make_status_badge_html,
)
from utils.image_utils import pil_image_to_png_bytes


def render_emergency_priority_page(model_status: Dict[str, Any]) -> None:
    """Render the Emergency Response Prioritization queue."""
    render_page_hero(
        kicker="Module 5  •  Response Triage Queue",
        title="Emergency Response Prioritization",
        subtitle=(
            "Buildings automatically ranked by damage severity and confidence score. "
            "Search, filter, escalate urgent cases, and update field inspection statuses."
        ),
    )

    all_records = list_assessments(order_by="priority")
    urgent_active = sum(
        1
        for r in all_records
        if r["inspection_priority"] == "Urgent Priority"
        and r["inspection_status"] in ("Pending", "In Progress", "Escalated")
    )
    high_active = sum(
        1
        for r in all_records
        if r["inspection_priority"] == "High Priority"
        and r["inspection_status"] in ("Pending", "In Progress", "Escalated")
    )
    inspected_cnt = sum(1 for r in all_records if r["inspection_status"] == "Inspected")
    closed_cnt = sum(1 for r in all_records if r["inspection_status"] == "Closed")

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Active Urgent Cases", urgent_active, "Destroyed • Immediate dispatch", "#DC2626")
    with k2:
        render_kpi_card("Active High Priority", high_active, "Major damage • Engineer review", "#F97316")
    with k3:
        render_kpi_card("Field Inspected", inspected_cnt, "Verified on-site", "#16A34A")
    with k4:
        render_kpi_card("Closed Cases", closed_cnt, "Resolved records", "#0F172A")

    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)

    if urgent_active > 0:
        st.markdown(
            f"""
            <div class="ss-banner-alert">
                <b>🚨 URGENT DISPATCH ALERT:</b> There are <b>{urgent_active}</b> active
                <b>Urgent Priority</b> structure(s) awaiting completion of emergency assessment.
            </div>
            """,
            unsafe_allow_html=True,
        )

    if not all_records:
        render_empty_state(
            title="No Buildings in Priority Queue",
            message=(
                "Analyze building images first to automatically populate the "
                "emergency response prioritization list."
            ),
            icon="🚨",
        )
        render_safety_disclaimer()
        return

    # Search & Filter Controls
    f1, f2, f3, f4, f5 = st.columns([1.6, 1.0, 1.0, 1.0, 0.9])
    with f1:
        search_q = st.text_input(
            "Search",
            placeholder="ID, filename, location, or notes...",
            key="ep_search",
        )
    with f2:
        prio_filter = st.selectbox("Priority", ["All"] + PRIORITY_LEVELS, key="ep_prio")
    with f3:
        status_filter = st.selectbox("Status", ["All"] + INSPECTION_STATUSES, key="ep_status")
    with f4:
        cat_filter = st.selectbox("Damage Category", ["All"] + DAMAGE_CLASSES, key="ep_cat")
    with f5:
        mode_choice = st.selectbox("Source", ["All", "AI Only", "Demo Only"], key="ep_mode")

    mode_key = "ai" if mode_choice == "AI Only" else ("demo" if mode_choice == "Demo Only" else None)

    filtered = list_assessments(
        search=search_q,
        priority=prio_filter,
        status=status_filter,
        predicted_class=cat_filter,
        mode_filter=mode_key,
        order_by="priority",
    )

    st.caption(f"Showing **{len(filtered)}** of **{len(all_records)}** total building assessment(s), sorted by priority severity.")

    if not filtered:
        st.info("No records match your current filter criteria.")
        render_safety_disclaimer()
        return

    # Compact Overview Table
    table_rows = [
        {
            "Priority Rank": r["priority_rank"],
            "Assessment ID": r["assessment_code"],
            "Priority": r["inspection_priority"],
            "Category": r["predicted_class"],
            "Confidence (%)": round(float(r["confidence_score"]), 1),
            "Status": r["inspection_status"],
            "Image": r["image_filename"],
            "Location": r["location_label"] or "—",
            "Source": "Demo" if r["is_demo"] else "AI Model",
            "Date": r["assessment_date"],
        }
        for r in filtered
    ]
    st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

    # Interactive Affected Buildings Map (when GPS coordinates exist)
    geo_count = sum(
        1 for r in filtered if r.get("latitude") is not None and r.get("longitude") is not None
    )
    if geo_count > 0:
        st.markdown("### Affected Buildings Map")
        st.plotly_chart(
            make_affected_buildings_map(filtered),
            width="stretch",
            key="ep_geo_map",
        )

    st.markdown("### Building Case Queue & Status Updates")

    for rec in filtered:
        meta = get_damage_meta(rec["predicted_class"])
        demo_tag = "  •  [DEMO]" if rec["is_demo"] else ""
        header = (
            f"{meta['badge_icon']}  {rec['inspection_priority'].upper()}  |  "
            f"{rec['assessment_code']}  —  {rec['predicted_class']} ({rec['confidence_score']:.1f}%)  "
            f"|  Status: {rec['inspection_status']}{demo_tag}"
        )
        with st.expander(header, expanded=(rec["priority_rank"] == 4 and rec["inspection_status"] == "Pending")):
            c_img, c_info, c_action = st.columns([0.95, 1.45, 1.15])
            loc_res_ep = None
            with c_img:
                img_path = rec.get("stored_image_path")
                if img_path and Path(img_path).exists():
                    loc_res_ep = analyze_and_highlight_damage(
                        img_path,
                        predicted_class=rec["predicted_class"],
                        sensitivity=0.55,
                    )
                    st.image(
                        loc_res_ep.annotated_image,
                        caption=f"{rec['image_filename']} ({len(loc_res_ep.zones)} zone(s) flagged)",
                        width="stretch",
                    )
                else:
                    st.info("Image file unavailable on disk.")
            with c_info:
                st.markdown(
                    f"{make_damage_badge_html(rec['predicted_class'])} &nbsp; "
                    f"{make_priority_badge_html(rec['inspection_priority'])} &nbsp; "
                    f"{make_status_badge_html(rec['inspection_status'])}",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f"""
                    - **Location:** {rec['location_label'] or 'Not specified'}
                    - **Disaster Type:** {rec['disaster_type']}
                    - **Assessed:** {rec['assessment_date']} {rec['assessment_time']}
                    - **Mode / Model:** {'Demo Heuristic (Not AI)' if rec['is_demo'] else rec['model_name']}
                    - **Recommended Action:** {rec['recommended_action']}
                    """
                )
                if rec.get("notes"):
                    st.caption(f"**Submission Notes:** {rec['notes']}")
                if rec.get("is_low_confidence"):
                    st.warning("Low-confidence classification — prioritize manual engineer review.")
                st.plotly_chart(
                    make_probability_bar_chart(
                        rec.get("class_probabilities", {}),
                        predicted_class=rec["predicted_class"],
                        height=175,
                    ),
                    use_container_width=True,
                    key=f"ep_prob_{rec['id']}",
                )
            with c_action:
                with st.form(key=f"ep_form_{rec['id']}"):
                    st.markdown("**Update Inspection Status**")
                    curr_idx = (
                        INSPECTION_STATUSES.index(rec["inspection_status"])
                        if rec["inspection_status"] in INSPECTION_STATUSES
                        else 0
                    )
                    new_status = st.selectbox(
                        "New Status",
                        options=INSPECTION_STATUSES,
                        index=curr_idx,
                        key=f"ep_sel_{rec['id']}",
                    )
                    new_notes = st.text_area(
                        "Inspector Notes",
                        value=rec.get("inspector_notes") or "",
                        height=95,
                        key=f"ep_notes_{rec['id']}",
                    )
                    if st.form_submit_button("💾 Save Status Update", type="primary", use_container_width=True):
                        ok = update_inspection_status(
                            rec["id"],
                            new_status=new_status,
                            inspector_notes=new_notes,
                        )
                        if ok:
                            st.success(f"Updated {rec['assessment_code']} to '{new_status}'.")
                            st.rerun()
                        else:
                            st.error("Record could not be updated.")

                try:
                    annot_bytes_ep = (
                        pil_image_to_png_bytes(loc_res_ep.annotated_image)
                        if loc_res_ep is not None
                        else None
                    )
                    pdf_bytes = generate_assessment_pdf(
                        rec,
                        annotated_image_bytes=annot_bytes_ep,
                        detected_zones=loc_res_ep.zones if loc_res_ep else None,
                    )
                    st.download_button(
                        label="📄 Download PDF Report",
                        data=pdf_bytes,
                        file_name=f"SiteScan_Report_{rec['assessment_code']}.pdf",
                        mime="application/pdf",
                        key=f"ep_pdf_{rec['id']}",
                        width="stretch",
                    )
                except ReportGenerationError as exc:
                    st.error(f"PDF error: {exc}")

    render_safety_disclaimer()
