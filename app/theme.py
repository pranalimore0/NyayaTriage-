"""Professional judicial analytics theme and reusable UI helpers for NyayaTriage."""

from __future__ import annotations

import html
import streamlit as st


NAVY_BG = "#0f172a"
NAVY_SURFACE = "#1e293b"
LIGHT_BG = "#f8fafc"
CARD_BG = "#ffffff"
BORDER_COLOR = "#e2e8f0"
PRIMARY_BLUE = "#2563eb"
ACCENT_TEAL = "#0d9488"
TEXT_DARK = "#0f172a"
TEXT_MUTED = "#475569"


def inject_custom_css() -> None:
    """Inject judicial analytics CSS: dark navy sidebar, light canvas, blue/teal accents."""
    st.markdown(
        f"""
        <style>
          /* Main light canvas */
          .stApp {{
            background-color: {LIGHT_BG};
            color: {TEXT_DARK};
            font-family: "Inter", system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
          }}

          /* Dark navy sidebar */
          section[data-testid="stSidebar"] {{
            background-color: {NAVY_BG};
            color: #f8fafc;
            border-right: 1px solid {NAVY_SURFACE};
          }}
          section[data-testid="stSidebar"] * {{
            color: #e2e8f0;
          }}
          section[data-testid="stSidebar"] .stRadio label {{
            padding: 6px 10px;
            border-radius: 6px;
            transition: background-color 0.15s ease;
          }}
          section[data-testid="stSidebar"] .stRadio label:hover {{
            background-color: {NAVY_SURFACE};
          }}

          /* KPI & Status Cards */
          .nt-card {{
            background: {CARD_BG};
            border: 1px solid {BORDER_COLOR};
            border-radius: 10px;
            padding: 16px 18px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
            height: 100%;
          }}
          .nt-kpi-label {{
            font-size: 12px;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: {TEXT_MUTED};
            margin-bottom: 6px;
          }}
          .nt-kpi-value {{
            font-size: 26px;
            font-weight: 700;
            color: {TEXT_DARK};
            line-height: 1.2;
          }}
          .nt-kpi-sub {{
            font-size: 12px;
            color: {ACCENT_TEAL};
            margin-top: 4px;
            font-weight: 500;
          }}

          /* Badges & Banners */
          .nt-badge {{
            display: inline-block;
            padding: 4px 10px;
            border-radius: 999px;
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 0.03em;
          }}
          .nt-badge-synthetic {{
            background: #fef3c7;
            color: #92400e;
            border: 1px solid #fcd34d;
          }}
          .nt-badge-uploaded {{
            background: #dbeafe;
            color: #1e40af;
            border: 1px solid #93c5fd;
          }}
          .nt-badge-trained {{
            background: #dcfce7;
            color: #166534;
          }}
          .nt-badge-unimpl {{
            background: #f1f5f9;
            color: #475569;
          }}
          .nt-notice {{
            background: #eff6ff;
            border-left: 4px solid {PRIMARY_BLUE};
            padding: 12px 16px;
            border-radius: 6px;
            font-size: 13px;
            color: {TEXT_DARK};
            margin: 12px 0;
          }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtitle: str = "") -> None:
    """Render a styled KPI card."""
    sub_html = f'<div class="nt-kpi-sub">{html.escape(subtitle)}</div>' if subtitle else ""
    st.markdown(
        f"""
        <div class="nt-card">
          <div class="nt-kpi-label">{html.escape(label)}</div>
          <div class="nt-kpi-value">{html.escape(value)}</div>
          {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_dataset_banner(is_synthetic: bool, dataset_name: str) -> None:
    """Render a clear banner indicating whether the active dataset is synthetic or uploaded."""
    if is_synthetic:
        badge = '<span class="nt-badge nt-badge-synthetic">100% SYNTHETIC DATA — NOT REAL JUDICIAL RECORDS</span>'
    else:
        badge = f'<span class="nt-badge nt-badge-uploaded">UPLOADED DATASET: {html.escape(dataset_name)}</span>'
    st.markdown(badge, unsafe_allow_html=True)
