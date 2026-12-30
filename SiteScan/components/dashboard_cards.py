"""Reusable KPI cards, page hero banners, and notice components."""

from __future__ import annotations

from typing import Any, Dict, Optional

import streamlit as st

from config import DEMO_MODE_NOTICE, SAFETY_DISCLAIMER


def render_page_hero(kicker: str, title: str, subtitle: str) -> None:
    """Render the dark-navy top banner for each page."""
    st.markdown(
        f"""
        <div class="ss-hero">
            <div class="ss-hero-kicker">{kicker}</div>
            <div class="ss-hero-title">{title}</div>
            <div class="ss-hero-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str | int,
    subtitle: str = "",
    accent_color: str = "#0F172A",
) -> None:
    """Render a crisp KPI metric card with colored top accent."""
    st.markdown(
        f"""
        <div class="ss-kpi" style="border-top-color:{accent_color};">
            <div class="ss-kpi-label">{label}</div>
            <div class="ss-kpi-value" style="color:{accent_color if accent_color in ('#DC2626', '#16A34A', '#F97316') else '#0F172A'};">{value}</div>
            <div class="ss-kpi-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_model_status_banner(model_status: Dict[str, Any]) -> None:
    """Show an unmistakable banner indicating real AI model vs Demo Preview."""
    if model_status.get("model_loaded"):
        model_name = model_status.get("model_name", "Trained Model")
        arch = model_status.get("architecture", "Keras")
        trained_at = model_status.get("trained_at") or "N/A"
        st.markdown(
            f"""
            <div class="ss-banner-ai">
                <b>AI Model Active:</b> <code>{model_name}</code> ({arch}) is loaded and performing
                genuine neural-network inference. Trained timestamp: {trained_at}.
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        err = model_status.get("load_error")
        err_html = f"<br/><b>Load Error:</b> {err}" if err else ""
        st.markdown(
            f"""
            <div class="ss-banner-demo">
                <b>⚠️ {DEMO_MODE_NOTICE}</b>{err_html}
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_safety_disclaimer() -> None:
    """Render the mandatory structural safety disclaimer box."""
    st.markdown(
        f"""
        <div class="ss-banner-disclaimer">
            <b>⚠️ {SAFETY_DISCLAIMER}</b>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_empty_state(
    title: str,
    message: str,
    icon: str = "📭",
) -> None:
    """Render a clean empty-state placeholder card."""
    st.markdown(
        f"""
        <div class="ss-empty">
            <div style="font-size:2rem;margin-bottom:0.35rem;">{icon}</div>
            <div class="ss-empty-title">{title}</div>
            <div style="font-size:0.89rem;max-width:520px;margin:0 auto;">{message}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(title: str, subtitle: Optional[str] = None) -> None:
    """Render a clean section heading with optional short helper caption."""
    st.markdown(f"<div class='ss-section-title'>{title}</div>", unsafe_allow_html=True)
    if subtitle:
        st.caption(subtitle)
