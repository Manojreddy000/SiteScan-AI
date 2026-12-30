"""Module 8: Interactive Plotly Analytics & Honest Model Evaluation Metrics."""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components.charts import (
    make_confidence_histogram,
    make_confusion_matrix_chart,
    make_damage_bar_chart,
    make_damage_pie_chart,
    make_history_trend_chart,
    make_priority_bar_chart,
    make_status_bar_chart,
    make_training_curves_chart,
)
from components.dashboard_cards import (
    render_empty_state,
    render_kpi_card,
    render_page_hero,
    render_safety_disclaimer,
    render_section_header,
)
from config import DAMAGE_CLASSES
from database.db_operations import (
    assessments_to_dataframe,
    get_dashboard_summary,
    list_assessments,
)
from utils.helpers import load_model_artifacts


def render_analytics_page(model_status: Dict[str, Any]) -> None:
    """Render interactive database analytics and real model evaluation reports."""
    render_page_hero(
        kicker="Module 8  •  Interactive Telemetry & Evaluation",
        title="Damage & Response Analytics",
        subtitle=(
            "Explore damage distributions, confidence statistics, historical trends, "
            "inspection progress, and genuine model evaluation metrics."
        ),
    )

    tab_ops, tab_eval = st.tabs(["📊 Operational Assessment Analytics", "🧠 AI Model Evaluation Metrics"])

    with tab_ops:
        scope = st.radio(
            "Dataset Filter",
            options=["All Records", "Trained AI Model Only", "Demo Preview Only"],
            horizontal=True,
            key="analytics_scope",
        )
        mode_key = "ai" if scope == "Trained AI Model Only" else ("demo" if scope == "Demo Preview Only" else None)
        summary = get_dashboard_summary(mode_filter=mode_key)
        records = list_assessments(mode_filter=mode_key, order_by="oldest")
        df = assessments_to_dataframe(records)

        if summary["total"] == 0:
            render_empty_state(
                title="No Analytics Data Available",
                message="Assess buildings on the Analyze Building page to generate interactive analytics.",
                icon="📈",
            )
        else:
            k1, k2, k3, k4 = st.columns(4)
            severe_pct = (summary["high_or_urgent_total"] / max(summary["total"], 1)) * 100.0
            with k1:
                render_kpi_card("Analyzed Buildings", summary["total"], f"AI: {summary['ai_count']} • Demo: {summary['demo_count']}", "#0F172A")
            with k2:
                render_kpi_card("Severe Share (Major+Destroyed)", f"{severe_pct:.1f}%", f"{summary['high_or_urgent_total']} building(s)", "#F97316")
            with k3:
                render_kpi_card("Mean Confidence", f"{summary['avg_confidence']:.1f}%", "Across filtered records", "#2563EB")
            with k4:
                done_cnt = summary["status_counts"].get("Inspected", 0) + summary["status_counts"].get("Closed", 0)
                done_pct = (done_cnt / max(summary["total"], 1)) * 100.0
                render_kpi_card("Completion Rate", f"{done_pct:.1f}%", f"{done_cnt} inspected/closed", "#16A34A")

            st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

            # Row 1: Category distribution
            c1, c2 = st.columns(2)
            with c1:
                st.plotly_chart(
                    make_damage_pie_chart(summary["class_counts"]),
                    use_container_width=True,
                    key="an_pie",
                )
            with c2:
                st.plotly_chart(
                    make_damage_bar_chart(summary["class_counts"]),
                    use_container_width=True,
                    key="an_bar",
                )

            # Row 2: Priority & Status reports
            c3, c4 = st.columns(2)
            with c3:
                st.plotly_chart(
                    make_priority_bar_chart(summary["priority_counts"]),
                    use_container_width=True,
                    key="an_prio",
                )
            with c4:
                st.plotly_chart(
                    make_status_bar_chart(summary["status_counts"]),
                    use_container_width=True,
                    key="an_stat",
                )

            # Row 3: Trends & Confidence
            c5, c6 = st.columns([1.25, 1.0])
            with c5:
                st.plotly_chart(
                    make_history_trend_chart(df),
                    use_container_width=True,
                    key="an_trend",
                )
            with c6:
                st.plotly_chart(
                    make_confidence_histogram(df),
                    use_container_width=True,
                    key="an_conf",
                )

            # Row 4: Statistics Table & Disaster Type Breakdown
            render_section_header("Building Damage Statistics by Category")
            stat_rows = []
            for cls_name in DAMAGE_CLASSES:
                sub = df[df["predicted_class"] == cls_name]
                cnt = int(len(sub))
                share = (cnt / max(len(df), 1)) * 100.0
                stat_rows.append(
                    {
                        "Damage Category": cls_name,
                        "Count": cnt,
                        "Share (%)": round(share, 1),
                        "Mean Confidence (%)": round(float(sub["confidence_score"].mean()), 1) if cnt else 0.0,
                        "Min Confidence (%)": round(float(sub["confidence_score"].min()), 1) if cnt else 0.0,
                        "Max Confidence (%)": round(float(sub["confidence_score"].max()), 1) if cnt else 0.0,
                    }
                )
            st.dataframe(pd.DataFrame(stat_rows), use_container_width=True, hide_index=True)

            if "disaster_type" in df.columns and not df.empty:
                dt_counts = df["disaster_type"].value_counts()
                fig_dt = go.Figure(
                    data=[
                        go.Bar(
                            x=dt_counts.index.tolist(),
                            y=dt_counts.values.tolist(),
                            marker_color="#0F172A",
                            text=dt_counts.values.tolist(),
                            textposition="outside",
                        )
                    ]
                )
                fig_dt.update_layout(
                    title="Assessments by Disaster Type",
                    height=280,
                    paper_bgcolor="#FFFFFF",
                    plot_bgcolor="#FFFFFF",
                    margin=dict(l=28, r=20, t=42, b=36),
                )
                fig_dt.update_yaxes(gridcolor="#E2E8F0", rangemode="tozero")
                st.plotly_chart(fig_dt, use_container_width=True, key="an_disaster_type")

    with tab_eval:
        artifacts = load_model_artifacts()
        eval_report = artifacts.get("evaluation")
        history = artifacts.get("history")
        metadata = artifacts.get("metadata")

        if not eval_report:
            render_empty_state(
                title="No Model Evaluation Report Available Yet",
                message=(
                    "SiteScan never displays fabricated accuracy or F1 scores. "
                    "Once you train and evaluate a model on a labeled dataset "
                    "(such as xBD) using `training/train.py` or `training/evaluate.py`, "
                    "genuine test accuracy, precision, recall, F1-score, confusion matrix, "
                    "and learning curves will appear automatically here."
                ),
                icon="🧪",
            )
            st.code(
                "# 1. Prepare xBD dataset\n"
                "python -m training.dataset_preparation --mode xbd --input-dir /path/to/xbd/train --output-dir data/prepared_dataset\n\n"
                "# 2. Train MobileNetV2 & evaluate on held-out test split\n"
                "python -m training.train --data-dir data/prepared_dataset --arch mobilenetv2 --epochs 20 --fine-tune-epochs 10\n\n"
                "# 3. Re-run evaluation anytime\n"
                "python -m training.evaluate --model-path model/saved_model/sitescan_mobilenetv2.keras --test-dir data/prepared_dataset/test",
                language="bash",
            )
        else:
            if metadata:
                st.success(
                    f"Showing real evaluation metrics for **{metadata.get('model_name', 'Trained Model')}** "
                    f"trained on `{metadata.get('dataset_name', 'dataset')}` "
                    f"({eval_report.get('num_test_samples', '?')} held-out test images)."
                )
            e1, e2, e3, e4 = st.columns(4)
            with e1:
                render_kpi_card("Test Accuracy", f"{eval_report['accuracy'] * 100:.2f}%", "Held-out split", "#16A34A")
            with e2:
                render_kpi_card("Weighted Precision", f"{eval_report['precision_weighted'] * 100:.2f}%", f"Macro: {eval_report['precision_macro']*100:.2f}%", "#0F172A")
            with e3:
                render_kpi_card("Weighted Recall", f"{eval_report['recall_weighted'] * 100:.2f}%", f"Macro: {eval_report['recall_macro']*100:.2f}%", "#2563EB")
            with e4:
                render_kpi_card("Weighted F1-Score", f"{eval_report['f1_weighted'] * 100:.2f}%", f"Macro: {eval_report['f1_macro']*100:.2f}%", "#F97316")

            st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

            cm = eval_report.get("confusion_matrix")
            labels = eval_report.get("classes", DAMAGE_CLASSES)
            if cm:
                st.plotly_chart(
                    make_confusion_matrix_chart(cm, labels),
                    use_container_width=True,
                    key="eval_cm_chart",
                )

            per_class = eval_report.get("per_class_report", {})
            rows = []
            for cls_name in labels:
                m = per_class.get(cls_name, {})
                rows.append(
                    {
                        "Class": cls_name,
                        "Precision": round(float(m.get("precision", 0.0)), 4),
                        "Recall": round(float(m.get("recall", 0.0)), 4),
                        "F1-Score": round(float(m.get("f1-score", 0.0)), 4),
                        "Support": int(m.get("support", 0)),
                    }
                )
            render_section_header("Per-Class Classification Report")
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

            if history:
                hc1, hc2 = st.columns(2)
                with hc1:
                    st.plotly_chart(
                        make_training_curves_chart(history, "accuracy", "Training vs Validation Accuracy"),
                        use_container_width=True,
                        key="eval_hist_acc",
                    )
                with hc2:
                    st.plotly_chart(
                        make_training_curves_chart(history, "loss", "Training vs Validation Loss"),
                        use_container_width=True,
                        key="eval_hist_loss",
                    )

    render_safety_disclaimer()
