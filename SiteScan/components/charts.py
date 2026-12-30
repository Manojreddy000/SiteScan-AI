"""Interactive Plotly chart builders for SiteScan dashboards and analytics."""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd
import plotly.graph_objects as go

from config import (
    DAMAGE_CLASSES,
    DAMAGE_INFO,
    INSPECTION_STATUSES,
    PRIORITY_COLORS,
    PRIORITY_LEVELS,
    STATUS_COLORS,
)

_FONT_FAMILY = "Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif"


def _apply_clean_layout(fig: go.Figure, height: int = 330, title: str = "") -> go.Figure:
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(size=14, color="#0F172A", family=_FONT_FAMILY),
            x=0.01,
            xanchor="left",
        )
        if title
        else None,
        font=dict(family=_FONT_FAMILY, color="#334155", size=12),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        height=height,
        margin=dict(l=28, r=20, t=42 if title else 18, b=36),
        hoverlabel=dict(bgcolor="#0F172A", font_color="#FFFFFF", font_size=12),
    )
    return fig


def make_damage_pie_chart(class_counts: Dict[str, int], title: str = "Damage Category Distribution") -> go.Figure:
    """Donut chart showing share of buildings per damage category."""
    labels = list(DAMAGE_CLASSES)
    values = [int(class_counts.get(c, 0)) for c in labels]
    colors = [str(DAMAGE_INFO[c]["color"]) for c in labels]

    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.52,
                marker=dict(colors=colors, line=dict(color="#FFFFFF", width=2)),
                textinfo="percent+value",
                textposition="inside",
                hovertemplate="<b>%{label}</b><br>Buildings: %{value}<br>Share: %{percent}<extra></extra>",
            )
        ]
    )
    _apply_clean_layout(fig, height=330, title=title)
    fig.update_layout(
        legend=dict(orientation="h", yanchor="bottom", y=-0.16, xanchor="center", x=0.5),
        annotations=[
            dict(
                text=f"<b>{sum(values)}</b><br><span style='font-size:11px'>Total</span>",
                x=0.5,
                y=0.5,
                font=dict(size=18, color="#0F172A"),
                showarrow=False,
            )
        ],
    )
    return fig


def make_damage_bar_chart(class_counts: Dict[str, int], title: str = "Buildings by Damage Severity") -> go.Figure:
    """Vertical bar chart of counts per damage class."""
    labels = list(DAMAGE_CLASSES)
    values = [int(class_counts.get(c, 0)) for c in labels]
    colors = [str(DAMAGE_INFO[c]["color"]) for c in labels]

    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=values,
                marker_color=colors,
                text=values,
                textposition="outside",
                hovertemplate="<b>%{x}</b><br>Count: %{y}<extra></extra>",
            )
        ]
    )
    _apply_clean_layout(fig, height=330, title=title)
    fig.update_yaxes(gridcolor="#E2E8F0", zeroline=True, zerolinecolor="#CBD5E1", rangemode="tozero")
    fig.update_xaxes(showgrid=False)
    return fig


def make_priority_bar_chart(priority_counts: Dict[str, int], title: str = "Emergency Inspection Priorities") -> go.Figure:
    """Horizontal bar chart ordered Urgent -> High -> Normal -> Low."""
    ordered = list(reversed(PRIORITY_LEVELS))
    values = [int(priority_counts.get(p, 0)) for p in ordered]
    colors = [PRIORITY_COLORS[p] for p in ordered]

    fig = go.Figure(
        data=[
            go.Bar(
                y=ordered,
                x=values,
                orientation="h",
                marker_color=colors,
                text=values,
                textposition="outside",
                hovertemplate="<b>%{y}</b><br>Cases: %{x}<extra></extra>",
            )
        ]
    )
    _apply_clean_layout(fig, height=290, title=title)
    fig.update_xaxes(gridcolor="#E2E8F0", rangemode="tozero")
    fig.update_yaxes(showgrid=False)
    return fig


def make_status_bar_chart(status_counts: Dict[str, int], title: str = "Inspection Status Breakdown") -> go.Figure:
    """Bar chart summarizing workflow statuses."""
    statuses = list(INSPECTION_STATUSES)
    values = [int(status_counts.get(s, 0)) for s in statuses]
    colors = [STATUS_COLORS[s] for s in statuses]

    fig = go.Figure(
        data=[
            go.Bar(
                x=statuses,
                y=values,
                marker_color=colors,
                text=values,
                textposition="outside",
                hovertemplate="<b>%{x}</b><br>Buildings: %{y}<extra></extra>",
            )
        ]
    )
    _apply_clean_layout(fig, height=290, title=title)
    fig.update_yaxes(gridcolor="#E2E8F0", rangemode="tozero")
    fig.update_xaxes(showgrid=False)
    return fig


def make_probability_bar_chart(
    class_probabilities: Dict[str, float],
    predicted_class: str = "",
    height: int = 230,
) -> go.Figure:
    """Single-prediction horizontal probability bar chart."""
    ordered = list(reversed(DAMAGE_CLASSES))
    values = [float(class_probabilities.get(c, 0.0)) for c in ordered]
    colors = [
        str(DAMAGE_INFO[c]["color"]) if c == predicted_class else "#CBD5E1"
        for c in ordered
    ]

    fig = go.Figure(
        data=[
            go.Bar(
                y=ordered,
                x=values,
                orientation="h",
                marker_color=colors,
                text=[f"{v:.1f}%" for v in values],
                textposition="outside",
                hovertemplate="<b>%{y}</b>: %{x:.2f}%<extra></extra>",
            )
        ]
    )
    _apply_clean_layout(fig, height=height, title="Class Probability Distribution")
    fig.update_xaxes(range=[0, 112], gridcolor="#E2E8F0", ticksuffix="%")
    fig.update_yaxes(showgrid=False)
    return fig


def make_history_trend_chart(df: pd.DataFrame, title: str = "Assessment History Trends") -> go.Figure:
    """Stacked daily assessment trend chart colored by damage severity."""
    fig = go.Figure()
    if df.empty or "assessment_date" not in df.columns:
        return _apply_clean_layout(fig, height=340, title=title)

    grouped = (
        df.groupby(["assessment_date", "predicted_class"])
        .size()
        .unstack(fill_value=0)
        .sort_index()
    )

    for cls_name in DAMAGE_CLASSES:
        y_vals = grouped[cls_name].tolist() if cls_name in grouped.columns else [0] * len(grouped)
        fig.add_trace(
            go.Bar(
                name=cls_name,
                x=grouped.index.tolist(),
                y=y_vals,
                marker_color=str(DAMAGE_INFO[cls_name]["color"]),
            )
        )

    _apply_clean_layout(fig, height=340, title=title)
    fig.update_layout(
        barmode="stack",
        legend=dict(orientation="h", yanchor="bottom", y=-0.24, xanchor="center", x=0.5),
    )
    fig.update_yaxes(gridcolor="#E2E8F0", title_text="Buildings Analyzed", rangemode="tozero")
    fig.update_xaxes(showgrid=False, title_text="Assessment Date")
    return fig


def make_confidence_histogram(df: pd.DataFrame, title: str = "Confidence Score Distribution") -> go.Figure:
    """Histogram of model/heuristic confidence percentages."""
    fig = go.Figure()
    if df.empty or "confidence_score" not in df.columns:
        return _apply_clean_layout(fig, height=300, title=title)

    for cls_name in DAMAGE_CLASSES:
        sub = df[df["predicted_class"] == cls_name]
        if sub.empty:
            continue
        fig.add_trace(
            go.Histogram(
                x=sub["confidence_score"],
                name=cls_name,
                marker_color=str(DAMAGE_INFO[cls_name]["color"]),
                opacity=0.80,
                xbins=dict(start=0, end=100, size=5),
            )
        )
    _apply_clean_layout(fig, height=300, title=title)
    fig.update_layout(
        barmode="overlay",
        legend=dict(orientation="h", yanchor="bottom", y=-0.28, xanchor="center", x=0.5),
    )
    fig.update_xaxes(title_text="Confidence (%)", range=[0, 100], gridcolor="#E2E8F0")
    fig.update_yaxes(title_text="Count", gridcolor="#E2E8F0")
    return fig


def make_confusion_matrix_chart(
    matrix: List[List[int]],
    labels: List[str],
    title: str = "Held-Out Test Confusion Matrix",
) -> go.Figure:
    """Interactive heatmap for real evaluation confusion matrices."""
    fig = go.Figure(
        data=go.Heatmap(
            z=matrix,
            x=labels,
            y=labels,
            colorscale=[[0, "#F8FAFC"], [0.5, "#FDBA74"], [1, "#EA580C"]],
            text=matrix,
            texttemplate="%{text}",
            textfont=dict(size=13, color="#0F172A"),
            hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>",
        )
    )
    _apply_clean_layout(fig, height=360, title=title)
    fig.update_xaxes(title_text="Predicted Class")
    fig.update_yaxes(title_text="True Class", autorange="reversed")
    return fig


def make_training_curves_chart(
    history: Dict[str, Any],
    metric: str = "accuracy",
    title: str = "Training vs Validation Accuracy",
) -> go.Figure:
    """Line chart plotting real Keras training history curves."""
    fig = go.Figure()
    train_vals = history.get(metric, [])
    val_vals = history.get(f"val_{metric}", [])
    epochs = list(range(1, max(len(train_vals), len(val_vals)) + 1))

    if train_vals:
        fig.add_trace(
            go.Scatter(
                x=epochs[: len(train_vals)],
                y=train_vals,
                mode="lines+markers",
                name=f"Train {metric.title()}",
                line=dict(color="#0F172A", width=2.5),
            )
        )
    if val_vals:
        fig.add_trace(
            go.Scatter(
                x=epochs[: len(val_vals)],
                y=val_vals,
                mode="lines+markers",
                name=f"Val {metric.title()}",
                line=dict(color="#F97316", width=2.5, dash="dash"),
            )
        )
    _apply_clean_layout(fig, height=300, title=title)
    fig.update_xaxes(title_text="Epoch", gridcolor="#E2E8F0")
    fig.update_yaxes(title_text=metric.title(), gridcolor="#E2E8F0")
    return fig


def make_affected_buildings_map(
    records: List[Dict[str, Any]],
    title: str = "Geolocated Building Assessments Map",
) -> go.Figure:
    """Interactive OpenStreetMap scatter map for assessments with GPS coordinates."""
    fig = go.Figure()
    geo_records = [
        r
        for r in records
        if r.get("latitude") is not None and r.get("longitude") is not None
    ]
    if not geo_records:
        return _apply_clean_layout(fig, height=320, title=title)

    for cls_name in DAMAGE_CLASSES:
        pts = [r for r in geo_records if r.get("predicted_class") == cls_name]
        if not pts:
            continue
        fig.add_trace(
            go.Scattermap(
                lat=[float(p["latitude"]) for p in pts],
                lon=[float(p["longitude"]) for p in pts],
                mode="markers",
                name=cls_name,
                marker=dict(size=14, color=str(DAMAGE_INFO[cls_name]["color"]), opacity=0.92),
                text=[
                    f"<b>{p['assessment_code']}</b><br>"
                    f"Class: {p['predicted_class']} ({p['confidence_score']:.1f}%)<br>"
                    f"Priority: {p['inspection_priority']}<br>"
                    f"Status: {p['inspection_status']}<br>"
                    f"Site: {p.get('location_label') or p['image_filename']}"
                    for p in pts
                ],
                hoverinfo="text",
            )
        )

    lats = [float(p["latitude"]) for p in geo_records]
    lons = [float(p["longitude"]) for p in geo_records]
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(size=14, color="#0F172A", family=_FONT_FAMILY),
            x=0.01,
            xanchor="left",
        ),
        map=dict(
            style="open-street-map",
            center=dict(lat=sum(lats) / len(lats), lon=sum(lons) / len(lons)),
            zoom=11 if len(geo_records) == 1 else 6,
        ),
        height=390,
        margin=dict(l=0, r=0, t=42, b=0),
        legend=dict(orientation="h", yanchor="bottom", y=0.01, xanchor="center", x=0.5, bgcolor="rgba(255,255,255,0.9)"),
        paper_bgcolor="#FFFFFF",
    )
    return fig
