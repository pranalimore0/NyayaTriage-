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
HEADING_DARK = "#17243A"
BODY_TEXT = "#263548"
SECONDARY_TEXT = "#526174"
METRIC_LABEL = "#34445A"
TEXT_DARK = HEADING_DARK
TEXT_MUTED = SECONDARY_TEXT


def inject_custom_css() -> None:
    """Inject judicial analytics CSS: dark navy sidebar, light canvas, accessible contrast."""
    st.markdown(
        f"""
        <style>
          /* Main light canvas */
          .stApp,
          [data-testid="stAppViewContainer"] {{
            background-color: {LIGHT_BG};
            color: {BODY_TEXT};
            font-family: "Inter", system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
          }}

          /* Main content headings & body text (excluding sidebar & Plotly charts) */
          [data-testid="stMain"] h1,
          [data-testid="stMain"] h2,
          [data-testid="stMain"] h3,
          [data-testid="stMain"] h4 {{
            color: {HEADING_DARK};
          }}
          [data-testid="stMain"] [data-testid="stMarkdownContainer"] p,
          [data-testid="stMain"] [data-testid="stMarkdownContainer"] li,
          [data-testid="stMain"] [data-testid="stMarkdownContainer"] strong {{
            color: {BODY_TEXT};
          }}
          [data-testid="stMain"] [data-testid="stCaptionContainer"],
          [data-testid="stMain"] [data-testid="stCaptionContainer"] p {{
            color: {SECONDARY_TEXT};
          }}

          /* Metrics */
          [data-testid="stMain"] [data-testid="stMetricLabel"],
          [data-testid="stMain"] [data-testid="stMetricLabel"] p {{
            color: {METRIC_LABEL};
            font-weight: 600;
          }}
          [data-testid="stMain"] [data-testid="stMetricValue"],
          [data-testid="stMain"] [data-testid="stMetricValue"] div {{
            color: {HEADING_DARK};
          }}

          /* Widget labels, Radio, Slider, Selectbox, NumberInput, TextInput */
          [data-testid="stMain"] [data-testid="stWidgetLabel"],
          [data-testid="stMain"] [data-testid="stWidgetLabel"] p,
          [data-testid="stMain"] [data-testid="stRadio"] label,
          [data-testid="stMain"] [data-testid="stRadio"] p {{
            color: {BODY_TEXT};
          }}
          [data-testid="stMain"] [data-testid="stSlider"] [data-testid="stThumbValue"],
          [data-testid="stMain"] [data-testid="stTickBarMin"],
          [data-testid="stMain"] [data-testid="stTickBarMax"] {{
            color: {BODY_TEXT};
          }}
          [data-testid="stMain"] [data-testid="stSelectbox"] div[data-baseweb="select"] > div,
          [data-testid="stMain"] [data-testid="stNumberInput"] input,
          [data-testid="stMain"] [data-testid="stTextInput"] input {{
            background-color: {CARD_BG};
            color: {BODY_TEXT};
            border-color: #cbd5e1;
          }}

          /* File uploader */
          [data-testid="stMain"] [data-testid="stFileUploaderDropzone"] {{
            background-color: {CARD_BG};
            border: 1px dashed #94a3b8;
            color: {BODY_TEXT};
          }}
          [data-testid="stMain"] [data-testid="stFileUploaderDropzoneInstructions"] div,
          [data-testid="stMain"] [data-testid="stFileUploaderDropzoneInstructions"] span,
          [data-testid="stMain"] [data-testid="stFileUploaderDropzoneInstructions"] small {{
            color: {SECONDARY_TEXT};
          }}

          /* Expander, Alerts, Tables, Buttons */
          [data-testid="stMain"] [data-testid="stExpander"] summary,
          [data-testid="stMain"] [data-testid="stExpander"] summary p {{
            color: {HEADING_DARK};
            font-weight: 600;
          }}
          [data-testid="stMain"] [data-testid="stAlert"] {{
            background-color: #eff6ff;
            border: 1px solid #bfdbfe;
            color: {HEADING_DARK};
          }}
          [data-testid="stMain"] [data-testid="stAlert"] p,
          [data-testid="stMain"] [data-testid="stAlert"] div {{
            color: {HEADING_DARK};
          }}
          div[data-baseweb="popover"] ul,
          div[data-baseweb="popover"] li {{
            background-color: {CARD_BG};
            color: {BODY_TEXT};
          }}
          [data-testid="stMain"] [data-testid="stTable"] th,
          [data-testid="stMain"] [data-testid="stTable"] td {{
            color: {BODY_TEXT};
          }}
          [data-testid="stMain"] button[kind="secondary"] {{
            background-color: {CARD_BG};
            color: {HEADING_DARK};
            border: 1px solid #cbd5e1;
          }}
          [data-testid="stMain"] button[kind="secondary"]:hover {{
            border-color: {PRIMARY_BLUE};
            color: {PRIMARY_BLUE};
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
