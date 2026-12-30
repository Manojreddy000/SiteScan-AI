"""Dark-navy branded sidebar navigation component for SiteScan."""

from __future__ import annotations

from typing import Any, Dict

import streamlit as st

from config import APP_NAME, APP_VERSION, NAV_PAGES

NAV_LABELS = {
    "Dashboard": "📊  Dashboard",
    "Analyze Building": "🛰️  Analyze Building",
    "Emergency Prioritization": "🚨  Emergency Prioritization",
    "Assessment History": "🗂️  Assessment History",
    "Analytics": "📈  Analytics",
    "About Project": "ℹ️  About Project",
}


def render_sidebar(
    model_status: Dict[str, Any],
    db_summary: Dict[str, Any],
) -> str:
    """Render the SiteScan sidebar and return the selected page name."""
    with st.sidebar:
        # Brand header with inline SVG emblem
        st.markdown(
            """
            <div style="display:flex;align-items:center;gap:12px;padding:6px 4px 10px 4px;">
                <div style="width:42px;height:42px;border-radius:10px;background:linear-gradient(135deg,#F97316,#EA580C);display:flex;align-items:center;justify-content:center;box-shadow:0 4px 14px rgba(249,115,22,0.35);flex-shrink:0;">
                    <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">
                        <path d="M3 21h18"/>
                        <path d="M5 21V7l7-4 7 4v14"/>
                        <path d="M9 11h2M13 11h2M9 15h2M13 15h2"/>
                    </svg>
                </div>
                <div>
                    <div style="font-size:1.22rem;font-weight:800;letter-spacing:-0.01em;color:#FFFFFF;line-height:1.1;">SiteScan</div>
                    <div style="font-size:0.70rem;color:#94A3B8;font-weight:500;letter-spacing:0.04em;">DAMAGE ASSESSMENT AI</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("<hr/>", unsafe_allow_html=True)

        # Navigation state sync
        if "nav_page" not in st.session_state or st.session_state["nav_page"] not in NAV_PAGES:
            st.session_state["nav_page"] = NAV_PAGES[0]

        current_idx = NAV_PAGES.index(st.session_state["nav_page"])
        selected = st.radio(
            label="Navigation",
            options=NAV_PAGES,
            index=current_idx,
            format_func=lambda p: NAV_LABELS.get(p, p),
            label_visibility="collapsed",
            key="sidebar_nav_radio",
        )
        st.session_state["nav_page"] = selected

        st.markdown("<hr/>", unsafe_allow_html=True)

        # Live AI Model Status Card
        is_loaded = bool(model_status.get("model_loaded", False))
        dot_color = "#22C55E" if is_loaded else "#F97316"
        status_title = "AI Model Loaded" if is_loaded else "Demo Preview Mode"
        status_detail = (
            f"{model_status.get('model_name', 'Keras Model')}"
            if is_loaded
            else "No trained model found.<br/>Using OpenCV heuristic preview."
        )
        st.markdown(
            f"""
            <div class="ss-sidebar-status">
                <div style="font-weight:700;color:#F8FAFC;margin-bottom:3px;">
                    <span class="ss-dot" style="background:{dot_color};"></span>{status_title}
                </div>
                <div style="color:#CBD5E1;font-size:0.74rem;">{status_detail}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Quick DB Snapshot
        total_rec = int(db_summary.get("total", 0))
        urgent_active = int(db_summary.get("high_priority_active", 0))
        st.markdown(
            f"""
            <div class="ss-sidebar-status" style="margin-top:8px;">
                <div style="display:flex;justify-content:space-between;margin-bottom:3px;">
                    <span style="color:#94A3B8;">Assessments</span>
                    <b style="color:#FFFFFF;">{total_rec}</b>
                </div>
                <div style="display:flex;justify-content:space-between;">
                    <span style="color:#94A3B8;">Active High/Urgent</span>
                    <b style="color:{'#F87171' if urgent_active > 0 else '#4ADE80'};">{urgent_active}</b>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
            <div style="margin-top:14px;padding:0 4px;font-size:0.69rem;color:#64748B;line-height:1.4;">
                {APP_NAME} v{APP_VERSION}<br/>
                Preliminary visual triage only.<br/>
                Not structural certification.
            </div>
            """,
            unsafe_allow_html=True,
        )

    return selected
