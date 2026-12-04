"""NyayaTriage Streamlit Application Entrypoint."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.pages_impl import (
    render_case_explorer_page,
    render_dataset_page,
    render_methodology_page,
    render_overview_page,
    render_prioritization_page,
    render_survival_lab_page,
)
from app.state import init_session_state
from app.theme import inject_custom_css

PAGES = {
    "Overview Dashboard": render_overview_page,
    "Dataset Upload and Validation": render_dataset_page,
    "Survival Analysis Laboratory": render_survival_lab_page,
    "Top-K Prioritization Workbench": render_prioritization_page,
    "Individual Case Explorer": render_case_explorer_page,
    "System Methodology and Limitations": render_methodology_page,
}


def main() -> None:
    st.set_page_config(
        page_title="NyayaTriage — Judicial Survival & Prioritization",
        page_icon="⚖️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()
    init_session_state()

    with st.sidebar:
        st.markdown("## ⚖️ NyayaTriage")
        st.caption("Judicial Backlog Survival & Triage")
        st.divider()
        selected_page = st.radio(
            "Navigation",
            list(PAGES.keys()),
            label_visibility="collapsed",
        )
        st.divider()
        st.caption("All triage weights are illustrative. Human review is required.")

    PAGES[selected_page]()


if __name__ == "__main__":
    main()
