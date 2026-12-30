"""Module 6: SQLite Assessment History, Audit Log, Export & Record Management."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any, Dict

import pandas as pd
import streamlit as st

from components.charts import make_probability_bar_chart
from components.dashboard_cards import (
    render_empty_state,
    render_page_hero,
    render_safety_disclaimer,
)
from config import DAMAGE_CLASSES, INSPECTION_STATUSES, PRIORITY_LEVELS
from database.db_operations import (
    assessments_to_dataframe,
    delete_assessment,
    get_status_audit_log,
    list_assessments,
    update_inspection_status,
)
from model.damage_locator import analyze_and_highlight_damage
from reports.report_generator import ReportGenerationError, generate_assessment_pdf
from utils.helpers import (
    format_file_size,
    make_damage_badge_html,
    make_priority_badge_html,
    make_status_badge_html,
)
from utils.image_utils import pil_image_to_png_bytes


def render_assessment_history_page(model_status: Dict[str, Any]) -> None:
    """Render searchable, filterable SQLite Assessment History browser."""
    render_page_hero(
        kicker="Module 6  •  SQLite Persistence & Audit Trail",
        title="Assessment History",
        subtitle=(
            "Browse, search, filter, export, inspect, update, or remove stored "
            "post-disaster building assessments and download individual PDF reports."
        ),
    )

    all_records = list_assessments(order_by="recent")
    if not all_records:
        render_empty_state(
            title="Assessment History is Empty",
            message=(
                "No assessments have been saved to the SQLite database yet. "
                "Analyze building images to begin building your history log."
            ),
            icon="🗂️",
        )
        render_safety_disclaimer()
        return

    # Filters
    with st.container(border=True):
        r1c1, r1c2, r1c3, r1c4 = st.columns([1.6, 1.0, 1.0, 1.0])
        with r1c1:
            search_q = st.text_input(
                "Search Records",
                placeholder="Assessment ID, filename, location, disaster type...",
                key="hist_search",
            )
        with r1c2:
            cat_filter = st.selectbox("Damage Category", ["All"] + DAMAGE_CLASSES, key="hist_cat")
        with r1c3:
            prio_filter = st.selectbox("Priority Level", ["All"] + PRIORITY_LEVELS, key="hist_prio")
        with r1c4:
            status_filter = st.selectbox("Inspection Status", ["All"] + INSPECTION_STATUSES, key="hist_status")

        r2c1, r2c2, r2c3, r2c4 = st.columns([1.0, 1.0, 1.0, 1.2])
        with r2c1:
            mode_choice = st.selectbox("Mode", ["All", "AI Model Only", "Demo Only"], key="hist_mode")
        with r2c2:
            use_dates = st.checkbox("Filter by Date Range", value=False, key="hist_date_toggle")
        with r2c3:
            d_from = st.date_input("From Date", value=date.today(), disabled=not use_dates, key="hist_dfrom")
        with r2c4:
            d_to = st.date_input("To Date", value=date.today(), disabled=not use_dates, key="hist_dto")

    mode_key = "ai" if mode_choice == "AI Model Only" else ("demo" if mode_choice == "Demo Only" else None)

    records = list_assessments(
        search=search_q,
        predicted_class=cat_filter,
        priority=prio_filter,
        status=status_filter,
        mode_filter=mode_key,
        date_from=str(d_from) if use_dates else None,
        date_to=str(d_to) if use_dates else None,
        order_by="recent",
    )

    bar_l, bar_r = st.columns([3, 1.2])
    with bar_l:
        st.markdown(f"**Matching Records: {len(records)}** (of {len(all_records)} total)")
    with bar_r:
        if records:
            df_export = assessments_to_dataframe(records)[
                [
                    "assessment_code",
                    "image_filename",
                    "disaster_type",
                    "location_label",
                    "predicted_class",
                    "confidence_score",
                    "damage_severity",
                    "inspection_priority",
                    "inspection_status",
                    "is_demo",
                    "model_name",
                    "assessment_date",
                    "assessment_time",
                    "inspector_notes",
                ]
            ]
            st.download_button(
                "⬇️ Export Filtered CSV",
                data=df_export.to_csv(index=False).encode("utf-8"),
                file_name="sitescan_assessment_history.csv",
                mime="text/csv",
                use_container_width=True,
            )

    if not records:
        st.info("No assessments match the active search or filter criteria.")
        render_safety_disclaimer()
        return

    # Summary Table
    summary_df = pd.DataFrame(
        [
            {
                "ID": r["assessment_code"],
                "Image Filename": r["image_filename"],
                "Category": r["predicted_class"],
                "Confidence (%)": round(float(r["confidence_score"]), 1),
                "Date": r["assessment_date"],
                "Time": r["assessment_time"],
                "Priority": r["inspection_priority"],
                "Status": r["inspection_status"],
                "Source": "Demo" if r["is_demo"] else "AI Model",
            }
            for r in records
        ]
    )
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

    st.markdown("<hr/>", unsafe_allow_html=True)
    st.markdown("### View Assessment Details & Manage Record")

    options_map = {
        f"{r['assessment_code']}  —  {r['image_filename']} ({r['predicted_class']}, {r['inspection_status']})": r
        for r in records
    }
    selected_label = st.selectbox(
        "Select an assessment record",
        options=list(options_map.keys()),
        key="hist_detail_select",
    )
    rec = options_map[selected_label]

    with st.container(border=True):
        c1, c2 = st.columns([1.0, 1.5])
        loc_hist = None
        with c1:
            img_path = rec.get("stored_image_path")
            if img_path and Path(img_path).exists():
                loc_hist = analyze_and_highlight_damage(
                    img_path,
                    predicted_class=rec["predicted_class"],
                    sensitivity=0.55,
                )
                view_tabs_h = st.tabs(["Highlighted", "Heatmap", "Original"])
                with view_tabs_h[0]:
                    st.image(loc_hist.annotated_image, caption=f"{len(loc_hist.zones)} zone(s) flagged", width="stretch")
                with view_tabs_h[1]:
                    st.image(loc_hist.heatmap_overlay, caption="Distress heatmap", width="stretch")
                with view_tabs_h[2]:
                    st.image(img_path, caption=rec["image_filename"], width="stretch")
            else:
                st.info("Stored image file not found on disk.")
            st.caption(
                f"Resolution: **{rec.get('image_width', '?')}×{rec.get('image_height', '?')} px**  \n"
                f"Format: **{rec.get('image_format') or 'IMG'}**  \n"
                f"Size: **{format_file_size(rec.get('file_size_kb'))}**"
            )

        with c2:
            st.markdown(
                f"#### {rec['assessment_code']}  &nbsp; "
                f"{make_damage_badge_html(rec['predicted_class'])} &nbsp; "
                f"{make_priority_badge_html(rec['inspection_priority'])} &nbsp; "
                f"{make_status_badge_html(rec['inspection_status'])}",
                unsafe_allow_html=True,
            )
            if rec["is_demo"]:
                st.warning("This record was created in **Demo Preview Mode** (untrained OpenCV heuristic, NOT a trained AI model).")

            st.markdown(
                f"""
                - **Confidence Score:** {rec['confidence_score']:.1f}%
                - **Damage Severity:** {rec['damage_severity']}
                - **Date & Time:** {rec['assessment_date']} at {rec['assessment_time']}
                - **Disaster Type:** {rec['disaster_type']}
                - **Location:** {rec['location_label'] or 'Not specified'}
                - **Model / Engine:** `{rec['model_name']}`
                - **Recommended Action:** {rec['recommended_action']}
                """
            )
            if rec.get("notes"):
                st.caption(f"**Submission Notes:** {rec['notes']}")

            st.plotly_chart(
                make_probability_bar_chart(
                    rec.get("class_probabilities", {}),
                    predicted_class=rec["predicted_class"],
                    height=195,
                ),
                use_container_width=True,
                key=f"hist_prob_{rec['id']}",
            )

        # Actions row: Update status, Download PDF, Delete
        a1, a2 = st.columns([1.4, 1.0])
        with a1:
            with st.form(key=f"hist_update_form_{rec['id']}"):
                st.markdown("**Update Status & Inspector Notes**")
                st_idx = (
                    INSPECTION_STATUSES.index(rec["inspection_status"])
                    if rec["inspection_status"] in INSPECTION_STATUSES
                    else 0
                )
                new_status = st.selectbox("Status", INSPECTION_STATUSES, index=st_idx)
                new_notes = st.text_area(
                    "Inspector Notes",
                    value=rec.get("inspector_notes") or "",
                    height=80,
                )
                if st.form_submit_button("💾 Save Changes", type="primary", use_container_width=True):
                    update_inspection_status(rec["id"], new_status, inspector_notes=new_notes)
                    st.success("Assessment record updated.")
                    st.rerun()

        with a2:
            st.markdown("**Export & Maintenance**")
            try:
                annot_hist_bytes = (
                    pil_image_to_png_bytes(loc_hist.annotated_image)
                    if loc_hist is not None
                    else None
                )
                pdf_bytes = generate_assessment_pdf(
                    rec,
                    annotated_image_bytes=annot_hist_bytes,
                    detected_zones=loc_hist.zones if loc_hist else None,
                )
                st.download_button(
                    label="📄 Download PDF Report",
                    data=pdf_bytes,
                    file_name=f"SiteScan_Report_{rec['assessment_code']}.pdf",
                    mime="application/pdf",
                    width="stretch",
                    key=f"hist_pdf_{rec['id']}",
                )
            except ReportGenerationError as exc:
                st.error(f"PDF generation error: {exc}")

            st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
            confirm_del = st.checkbox(
                f"Confirm deletion of {rec['assessment_code']}",
                key=f"hist_confirm_del_{rec['id']}",
            )
            if st.button(
                "🗑️ Delete Assessment Record",
                disabled=not confirm_del,
                key=f"hist_del_{rec['id']}",
                use_container_width=True,
            ):
                delete_assessment(rec["id"], delete_image_file=False)
                st.success(f"Deleted record {rec['assessment_code']}.")
                st.rerun()

        # Status Audit Trail
        audit = get_status_audit_log(rec["id"])
        if audit:
            with st.expander(f"Status Audit Log ({len(audit)} entries)"):
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "Timestamp": a["changed_at"],
                                "Previous Status": a["old_status"] or "—",
                                "New Status": a["new_status"],
                                "Note": a["note"],
                            }
                            for a in audit
                        ]
                    ),
                    use_container_width=True,
                    hide_index=True,
                )

    render_safety_disclaimer()
