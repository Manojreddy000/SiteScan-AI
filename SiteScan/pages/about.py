"""About Project, Architecture, Dataset Mapping & Maintenance Utilities."""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd
import streamlit as st

from components.dashboard_cards import (
    render_model_status_banner,
    render_page_hero,
    render_safety_disclaimer,
    render_section_header,
)
from config import APP_FULL_TITLE, APP_VERSION, DAMAGE_CLASSES, DAMAGE_INFO, XBD_LABEL_MAP
from database.db_operations import delete_demo_assessments, get_dashboard_summary


def render_about_page(model_status: Dict[str, Any]) -> None:
    """Render comprehensive academic project documentation inside the app."""
    render_page_hero(
        kicker=f"Final-Year Academic Project  •  v{APP_VERSION}",
        title="About SiteScan",
        subtitle=APP_FULL_TITLE,
    )

    render_model_status_banner(model_status)

    col_a, col_b = st.columns([1.35, 1.0])
    with col_a:
        with st.container(border=True):
            render_section_header("Abstract")
            st.write(
                "Following major natural disasters such as earthquakes, floods, storms, and "
                "landslides, emergency management teams must triage thousands of structures "
                "under severe time and personnel constraints. **SiteScan** is a modular, "
                "full-stack decision-support system built with Python, Streamlit, TensorFlow/Keras, "
                "OpenCV, SQLite, Plotly, and ReportLab. It accepts building imagery, runs "
                "deep-learning classification (MobileNetV2 transfer learning or custom CNN) "
                "into four standardized damage tiers, prioritizes inspections, maintains an "
                "auditable SQLite history, and generates downloadable A4 PDF assessment reports."
            )

        with st.container(border=True):
            render_section_header("System Pipeline Architecture")
            st.markdown(
                """
                <div class="ss-flow-grid">
                    <div class="ss-flow-step"><b>1. Upload</b>JPG / JPEG / PNG validation & quality check</div>
                    <div class="ss-flow-step"><b>2. Preprocess</b>EXIF fix, RGB, 224×224 resize & normalize</div>
                    <div class="ss-flow-step"><b>3. AI Model</b>MobileNetV2 / CNN softmax classification</div>
                    <div class="ss-flow-step"><b>4. Triage</b>4-level severity & priority ranking</div>
                    <div class="ss-flow-step"><b>5. Persist</b>SQLite DB + audit log history</div>
                    <div class="ss-flow-step"><b>6. Report</b>Plotly analytics & ReportLab PDF export</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with col_b:
        with st.container(border=True):
            render_section_header("Technology Stack")
            stack_rows = [
                ("Language", "Python 3.9+"),
                ("Web Frontend", "Streamlit"),
                ("Deep Learning", "TensorFlow & Keras (MobileNetV2 / CNN)"),
                ("Computer Vision", "OpenCV & Pillow"),
                ("Data Science", "NumPy, Pandas & Scikit-learn"),
                ("Database", "SQLite (WAL mode + Audit Log)"),
                ("Visualization", "Plotly"),
                ("PDF Reporting", "ReportLab"),
                ("Testing", "Pytest"),
            ]
            st.dataframe(
                pd.DataFrame(stack_rows, columns=["Layer", "Technology"]),
                use_container_width=True,
                hide_index=True,
            )

    with st.container(border=True):
        render_section_header("xBD Dataset Label Mapping & Emergency Priorities")
        st.write(
            "SiteScan follows the official four-class post-disaster damage taxonomy from the "
            "**xBD (xView2) Building Damage Assessment Dataset** ([xview2.org](https://xview2.org/)). "
            "The xBD label `un-classified` is intentionally excluded during supervised training."
        )
        inv_map = {v: k for k, v in XBD_LABEL_MAP.items()}
        mapping_rows = []
        for cls_name in DAMAGE_CLASSES:
            info = DAMAGE_INFO[cls_name]
            mapping_rows.append(
                {
                    "xBD Original Subtype": inv_map.get(cls_name, "—"),
                    "SiteScan Category": cls_name,
                    "Class Index": info["index"],
                    "Severity Level": info["severity"],
                    "Emergency Priority": info["priority"],
                    "Recommended Action": info["recommended_action"],
                }
            )
        st.dataframe(pd.DataFrame(mapping_rows), use_container_width=True, hide_index=True)

    with st.container(border=True):
        render_section_header("How to Train & Integrate a Real AI Model")
        st.markdown(
            "No trained weights are bundled in this repository so that no fake accuracy "
            "metrics or fabricated predictions are ever presented. Follow these steps "
            "to train on the real xBD dataset (or any folder-organized dataset):"
        )
        st.code(
            "# 1. Prepare building crops from xBD (train/val/test stratified splits)\n"
            "python -m training.dataset_preparation \\\n"
            "    --mode xbd \\\n"
            "    --input-dir /path/to/xbd/train \\\n"
            "    --output-dir data/prepared_dataset \\\n"
            "    --padding-ratio 0.25\n\n"
            "# Or split existing class folders (no_damage, minor_damage, major_damage, destroyed)\n"
            "python -m training.dataset_preparation \\\n"
            "    --mode folders \\\n"
            "    --input-dir /path/to/class_folders \\\n"
            "    --output-dir data/prepared_dataset\n\n"
            "# 2. Train MobileNetV2 Transfer Learning (two-stage: frozen head + fine-tuning)\n"
            "python -m training.train \\\n"
            "    --data-dir data/prepared_dataset \\\n"
            "    --arch mobilenetv2 \\\n"
            "    --epochs 20 \\\n"
            "    --fine-tune-epochs 10 \\\n"
            "    --batch-size 32\n\n"
            "# 3. Restart Streamlit — SiteScan automatically detects model/saved_model/sitescan_mobilenetv2.keras!",
            language="bash",
        )

    with st.container(border=True):
        render_section_header("Database Maintenance & Demo Data Cleanup")
        summary = get_dashboard_summary()
        st.write(
            f"Current SQLite inventory: **{summary['total']}** total record(s) — "
            f"**{summary['ai_count']}** trained AI prediction(s) and "
            f"**{summary['demo_count']}** demo preview record(s)."
        )
        if summary["demo_count"] > 0:
            confirm_clear = st.checkbox(
                f"Confirm removal of all {summary['demo_count']} demo preview record(s) (keeps AI records intact)",
                key="about_confirm_clear_demo",
            )
            if st.button("🧹 Clear Demo Records Only", disabled=not confirm_clear):
                removed = delete_demo_assessments(delete_image_files=False)
                st.success(f"Removed {removed} demo preview record(s) from SQLite.")
                st.rerun()

    render_safety_disclaimer()
