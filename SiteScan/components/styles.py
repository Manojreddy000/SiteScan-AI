"""Global CSS theme for SiteScan (dark navy, crisp white, orange/red/green accents)."""

from __future__ import annotations

import streamlit as st


GLOBAL_CSS = """
<style>
    /* Import crisp geometric sans-serif */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    }

    /* Main canvas background */
    .stApp {
        background-color: #F4F6FA;
        color: #0F172A;
    }

    /* Tighten main block padding */
    .main .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
        max-width: 1380px;
    }

    /* Hide default Streamlit hamburger footer noise */
    footer { visibility: hidden; }
    #MainMenu { visibility: hidden; }

    /* Dark Navy Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0B1220 0%, #0F172A 55%, #162238 100%);
        border-right: 1px solid #1E293B;
    }
    section[data-testid="stSidebar"] * {
        color: #E2E8F0;
    }
    section[data-testid="stSidebar"] hr {
        border-color: rgba(148, 163, 184, 0.22);
        margin: 0.9rem 0;
    }

    /* Sidebar navigation radio styled as sleek command buttons */
    section[data-testid="stSidebar"] div[role="radiogroup"] {
        gap: 0.35rem;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid transparent;
        border-radius: 10px;
        padding: 0.58rem 0.85rem;
        cursor: pointer;
        transition: all 0.16s ease;
        width: 100%;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
        background: rgba(249, 115, 22, 0.14);
        border-color: rgba(249, 115, 22, 0.35);
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label[data-checked="true"],
    section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
        background: linear-gradient(90deg, #F97316 0%, #EA580C 100%);
        border-color: #FB923C;
        box-shadow: 0 4px 12px rgba(249, 115, 22, 0.32);
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p {
        color: #FFFFFF !important;
        font-weight: 700 !important;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label div[data-testid="stMarkdownContainer"] p {
        font-size: 0.91rem;
        font-weight: 500;
        color: #E2E8F0;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child {
        display: none;
    }

    /* Page Hero Header */
    .ss-hero {
        background: linear-gradient(120deg, #0F172A 0%, #1E293B 65%, #27374D 100%);
        border-radius: 14px;
        padding: 1.3rem 1.6rem;
        color: #FFFFFF;
        margin-bottom: 1.2rem;
        border-left: 5px solid #F97316;
        box-shadow: 0 6px 20px rgba(15, 23, 42, 0.10);
    }
    .ss-hero-kicker {
        color: #FDBA74;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.11em;
        text-transform: uppercase;
        margin-bottom: 0.25rem;
    }
    .ss-hero-title {
        font-size: 1.62rem;
        font-weight: 800;
        line-height: 1.2;
        margin: 0 0 0.3rem 0;
        color: #FFFFFF;
    }
    .ss-hero-sub {
        font-size: 0.90rem;
        color: #CBD5E1;
        margin: 0;
    }

    /* Metric KPI Card */
    .ss-kpi {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1rem 1.15rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        border-top: 4px solid #0F172A;
        height: 100%;
    }
    .ss-kpi-label {
        font-size: 0.74rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #64748B;
        margin-bottom: 0.35rem;
    }
    .ss-kpi-value {
        font-size: 1.95rem;
        font-weight: 800;
        line-height: 1.1;
        color: #0F172A;
        margin-bottom: 0.22rem;
    }
    .ss-kpi-sub {
        font-size: 0.77rem;
        color: #475569;
    }

    /* Clean Content Card */
    .ss-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1.1rem 1.25rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        margin-bottom: 0.9rem;
    }
    .ss-section-title {
        font-size: 1.02rem;
        font-weight: 700;
        color: #0F172A;
        margin: 0 0 0.65rem 0;
        display: flex;
        align-items: center;
        gap: 0.45rem;
    }

    /* Status & Disclaimer Banners */
    .ss-banner-demo {
        background: #FFF7ED;
        border: 1px solid #FDBA74;
        border-left: 5px solid #F97316;
        border-radius: 10px;
        padding: 0.78rem 1rem;
        color: #9A3412;
        font-size: 0.84rem;
        line-height: 1.45;
        margin-bottom: 1rem;
    }
    .ss-banner-ai {
        background: #F0FDF4;
        border: 1px solid #86EFAC;
        border-left: 5px solid #16A34A;
        border-radius: 10px;
        padding: 0.72rem 1rem;
        color: #166534;
        font-size: 0.84rem;
        line-height: 1.45;
        margin-bottom: 1rem;
    }
    .ss-banner-disclaimer {
        background: #F1F5F9;
        border: 1px solid #CBD5E1;
        border-left: 4px solid #0F172A;
        border-radius: 9px;
        padding: 0.72rem 1rem;
        color: #334155;
        font-size: 0.79rem;
        line-height: 1.45;
        margin-top: 1.1rem;
    }
    .ss-banner-alert {
        background: #FEF2F2;
        border: 1px solid #FCA5A5;
        border-left: 5px solid #DC2626;
        border-radius: 10px;
        padding: 0.75rem 1rem;
        color: #991B1B;
        font-size: 0.85rem;
        margin-bottom: 0.9rem;
    }

    /* Empty State Card */
    .ss-empty {
        background: #FFFFFF;
        border: 1.5px dashed #CBD5E1;
        border-radius: 14px;
        padding: 2.2rem 1.5rem;
        text-align: center;
        color: #475569;
        margin: 0.8rem 0 1rem 0;
    }
    .ss-empty-title {
        font-size: 1.12rem;
        font-weight: 700;
        color: #0F172A;
        margin-bottom: 0.35rem;
    }

    /* Primary Buttons */
    .stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #F97316 0%, #EA580C 100%);
        border: none;
        color: #FFFFFF;
        font-weight: 600;
        border-radius: 8px;
        box-shadow: 0 3px 10px rgba(249, 115, 22, 0.28);
    }
    .stButton > button[kind="primary"]:hover {
        background: linear-gradient(90deg, #EA580C 0%, #C2410C 100%);
        color: #FFFFFF;
    }

    /* Sidebar status pill */
    .ss-sidebar-status {
        background: rgba(255, 255, 255, 0.06);
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 10px;
        padding: 0.7rem 0.85rem;
        font-size: 0.78rem;
        line-height: 1.45;
    }
    .ss-dot {
        display: inline-block;
        width: 8px;
        height: 8px;
        border-radius: 50%;
        margin-right: 6px;
        vertical-align: middle;
    }

    /* Result header card */
    .ss-result-box {
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.75rem;
    }

    /* Clean architectural pipeline boxes */
    .ss-flow-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(145px, 1fr));
        gap: 0.65rem;
        margin: 0.8rem 0;
    }
    .ss-flow-step {
        background: #F8FAFC;
        border: 1px solid #CBD5E1;
        border-top: 3px solid #F97316;
        border-radius: 10px;
        padding: 0.75rem;
        text-align: center;
        font-size: 0.81rem;
    }
    .ss-flow-step b {
        display: block;
        color: #0F172A;
        margin-bottom: 0.2rem;
        font-size: 0.84rem;
    }
</style>
"""


def inject_global_styles() -> None:
    """Inject the SiteScan stylesheet once per page render."""
    st.markdown(GLOBAL_CSS, unsafe_allow_html=True)
