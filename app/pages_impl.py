"""Six-page Streamlit UI implementation for NyayaTriage."""

from __future__ import annotations

import html
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from nyayatriage.prioritization import (
    ILLUSTRATIVE_POLICY_DISCLAIMER,
    PolicyWeights,
    PrioritizationConfig,
    compute_priority_scores,
    filter_eligible_pending_cases,
    rank_and_select_top_k,
)
from nyayatriage.survival import (
    diagnose_proportional_hazards,
    feature_diagnostics_to_frame,
    select_representative_cases,
)
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from validate_synthetic_data import validate_dataset

from app.state import DEFAULT_SYNTHETIC_CSV, get_active_state, set_active_dataset
from app.theme import (
    ACCENT_TEAL,
    PRIMARY_BLUE,
    render_dataset_banner,
    render_kpi_card,
)


def _render_model_status_cards(cards) -> None:
    cols = st.columns(4)
    for col, card in zip(cols, cards):
        with col:
            if card.status == "trained" and card.metrics:
                badge = '<span class="nt-badge nt-badge-trained">TRAINED</span>'
                c_idx = card.metrics.get("c_index")
                ibs = card.metrics.get("integrated_brier_score")
                c_str = f"{c_idx:.4f}" if c_idx is not None else "N/A"
                ibs_str = f"{ibs:.4f}" if ibs is not None else "N/A"
                metrics_html = (
                    f"<p style='margin:6px 0 2px;font-size:13px;color:#263548;'><strong>C-index:</strong> {c_str}</p>"
                    f"<p style='margin:2px 0;font-size:13px;color:#263548;'><strong>IPCW IBS:</strong> {ibs_str}</p>"
                )
            else:
                badge = '<span class="nt-badge nt-badge-unimpl">NOT IMPLEMENTED</span>'
                metrics_html = (
                    "<p style='margin:6px 0 2px;font-size:13px;color:#526174;'><strong>C-index:</strong> —</p>"
                    "<p style='margin:2px 0;font-size:13px;color:#526174;'><strong>IPCW IBS:</strong> —</p>"
                )

            st.markdown(
                f"""
                <div class="nt-card">
                  <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;">
                    <strong style="font-size:15px;color:#17243A;">{html.escape(card.model_name)}</strong>
                    {badge}
                  </div>
                  <div style="font-size:12px;color:#64748b;margin-top:4px;">{html.escape(card.family)}</div>
                  {metrics_html}
                  <div style="font-size:11px;color:#475569;margin-top:8px;border-top:1px solid #f1f5f9;padding-top:6px;">
                    {html.escape(card.notes)}
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


# ---------------------------------------------------------------------------
# 1. Overview Dashboard
# ---------------------------------------------------------------------------
def render_overview_page() -> None:
    df, schema, is_synthetic, dataset_name, bundle = get_active_state()
    render_dataset_banner(is_synthetic, dataset_name)
    st.title("Overview Dashboard")
    st.caption("High-level judicial backlog summary and live survival model status.")

    total_cases = len(df)
    pending_cases = int((df[schema.event_column] == 0).sum())
    disposed_cases = int((df[schema.event_column] == 1).sum())
    c_idx = bundle.eval_report.c_index
    ibs = bundle.eval_report.integrated_brier_score

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Total Cases", f"{total_cases:,}", dataset_name)
    with k2:
        render_kpi_card("Pending (Censored)", f"{pending_cases:,}", f"{pending_cases / total_cases:.1%} of active dataset")
    with k3:
        render_kpi_card("Disposed (Observed)", f"{disposed_cases:,}", f"{disposed_cases / total_cases:.1%} of active dataset")
    with k4:
        c_str = f"{c_idx:.4f}" if c_idx is not None else "N/A"
        ibs_str = f"IPCW IBS: {ibs:.4f}" if ibs is not None else "IPCW IBS: N/A"
        render_kpi_card("Cox PH C-Index", c_str, ibs_str)

    st.subheader("Model-Status Cards")
    _render_model_status_cards(bundle.cards)
    st.markdown(
    """
    <div class="nt-notice">
        Model metrics are evaluated on synthetic demonstration data and do not
        establish predictive validity on real court records.
    </div>
    """,
    unsafe_allow_html=True,
)
    with st.expander("Metric Definitions"):
        st.markdown(
            "- **C-index**: Discrimination between comparable case pairs (higher = better ordering of disposal times).\n"
            "- **IPCW Integrated Brier Score**: Prediction error accounting for censoring; lower is generally better over the specified evaluation interval."
        )

    st.subheader("Dataset Distributions")
    c_left, c_right = st.columns(2)
    with c_left:
        if "type_name" in df.columns:
            type_counts = (
                df.groupby(["type_name", schema.event_column])
                .size()
                .reset_index(name="count")
            )
            type_counts["Status"] = type_counts[schema.event_column].map({0: "Pending (Censored)", 1: "Disposed"})
            fig_type = px.bar(
                type_counts,
                x="type_name",
                y="count",
                color="Status",
                barmode="stack",
                title="Case Volume by Type & Disposal Status",
                color_discrete_map={"Pending (Censored)": ACCENT_TEAL, "Disposed": PRIMARY_BLUE},
            )
            fig_type.update_layout(xaxis_title="", yaxis_title="Cases", margin=dict(t=45, b=20))
            st.plotly_chart(fig_type, use_container_width=True)

    with c_right:
        dur_df = df[[schema.duration_column, schema.event_column]].copy()
        dur_df["Status"] = dur_df[schema.event_column].map({0: "Pending (Censored)", 1: "Disposed"})
        fig_dur = px.histogram(
            dur_df,
            x=schema.duration_column,
            color="Status",
            nbins=40,
            barmode="overlay",
            opacity=0.7,
            title="Observed Duration Distribution (Days)",
            color_discrete_map={"Pending (Censored)": ACCENT_TEAL, "Disposed": PRIMARY_BLUE},
        )
        fig_dur.update_layout(xaxis_title="Duration (Days)", yaxis_title="Count", margin=dict(t=45, b=20))
        st.plotly_chart(fig_dur, use_container_width=True)


# ---------------------------------------------------------------------------
# 2. Dataset Upload and Validation
# ---------------------------------------------------------------------------
def render_dataset_page() -> None:
    df, schema, is_synthetic, dataset_name, _ = get_active_state()
    render_dataset_banner(is_synthetic, dataset_name)
    st.title("Dataset Upload and Validation")
    st.caption("Upload a judicial survival CSV or validate the default synthetic dataset.")

    col_up, col_reset = st.columns([3, 1])
    with col_up:
        uploaded = st.file_uploader("Upload CSV file", type=["csv"])
    with col_reset:
        st.write("")
        st.write("")
        if st.button("Reset to Default Synthetic Dataset", use_container_width=True):
            default_df = pd.read_csv(DEFAULT_SYNTHETIC_CSV, keep_default_na=True)
            set_active_dataset(default_df, "nyayatriage_synthetic_cases.csv", is_synthetic=True)
            st.success("Reset to validated synthetic dataset.")
            st.rerun()

    if uploaded is not None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
            tmp.write(uploaded.getbuffer())
            tmp_path = Path(tmp.name)

        try:
            uploaded_df = pd.read_csv(tmp_path, keep_default_na=True)
            required_core = {schema.id_column, schema.duration_column, schema.event_column}
            missing_core = required_core - set(uploaded_df.columns)
            if missing_core:
                st.error(f"Uploaded CSV is missing required survival columns: {sorted(missing_core)}")
            else:
                set_active_dataset(uploaded_df, uploaded.name, is_synthetic=False)
                st.success(f"Loaded '{uploaded.name}' ({len(uploaded_df):,} records) and re-fitted Cox PH.")
                df, schema, is_synthetic, dataset_name, _ = get_active_state()
        except Exception as exc:
            st.error(f"Failed to load uploaded CSV: {exc}")
        finally:
            tmp_path.unlink(missing_ok=True)

    st.subheader("Validation Checks")
    if is_synthetic:
        passed, report_lines = validate_dataset(DEFAULT_SYNTHETIC_CSV)
        if passed:
            st.markdown(
                             """
                                <div style="
                                background-color: #dcfce7;
                                color: #166534;
                                border: 1px solid #86efac;
                                border-radius: 8px;
                                padding: 14px 18px;
                                font-size: 15px;
                                font-weight: 600;
                            ">
                            ✓ All 11 synthetic dataset validation checks passed.
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
        else:
            st.error("Synthetic dataset validation failed.")
        st.code("\n".join(report_lines), language="text")
    else:
        checks = [
            ("Non-empty dataset", len(df) > 0, f"rows={len(df):,}"),
            ("Unique ID column present", schema.id_column in df.columns, schema.id_column),
            ("Positive durations", bool((df[schema.duration_column] > 0).all()), f"min={df[schema.duration_column].min()}"),
            ("Binary event indicator {0, 1}", bool(df[schema.event_column].isin([0, 1]).all()), f"event_rate={df[schema.event_column].mean():.2%}"),
        ]
        check_df = pd.DataFrame(checks, columns=["Check", "Passed", "Detail"])
        st.dataframe(check_df, use_container_width=True, hide_index=True)

    st.subheader("Active Dataset Preview (First 25 Rows)")
    st.dataframe(df.head(25), use_container_width=True)


# ---------------------------------------------------------------------------
# 3. Survival Analysis Laboratory
# ---------------------------------------------------------------------------
def render_survival_lab_page() -> None:
    df, schema, is_synthetic, dataset_name, bundle = get_active_state()
    render_dataset_banner(is_synthetic, dataset_name)
    st.title("Survival Analysis Laboratory")
    st.caption("Cox Proportional Hazards training diagnostics, covariate effects, and individual survival curves.")

    _render_model_status_cards(bundle.cards)

    st.subheader("Training Configuration & Leakage Safeguards")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("Train / Test Split", f"{len(bundle.split.train_df):,} / {len(bundle.split.test_df):,}")
    with c2:
        st.metric("Transformed Features", f"{len(bundle.preprocessor.feature_names_out_)}")
    with c3:
        conv = bundle.model.fit_result_.converged if bundle.model.fit_result_ else False
        n_it = bundle.model.fit_result_.n_iter if bundle.model.fit_result_ else 0
        st.metric("Cox PH Convergence", f"{'Yes' if conv else 'No'} ({n_it} iters)")

    with st.expander("Excluded Identifier & Target-Leaking Columns"):
        st.write("**Excluded Identifiers:**", ", ".join(schema.excluded_identifier_columns))
        st.write("**Excluded Leakage / Target Columns:**", ", ".join(schema.excluded_leakage_columns))

    st.subheader("Individual Survival Curves S(t | x) — Selected Test Cases")
    selected_df = select_representative_cases(
        bundle.split.test_df,
        bundle.test_risk_scores,
        schema=schema,
        n_cases=4,
    )
    predictor_cols = list(bundle.split.active_numerical_features + bundle.split.active_categorical_features)
    X_sel = bundle.preprocessor.transform(selected_df[predictor_cols])
    times_grid, surv_mat = bundle.model.predict_survival_function(X_sel)

    fig_surv = go.Figure()
    palette = [PRIMARY_BLUE, ACCENT_TEAL, "#d97706", "#dc2626"]
    for idx, row in selected_df.iterrows():
        label = f"{row[schema.id_column]} ({row.get('type_name', 'Case')})"
        fig_surv.add_trace(
            go.Scatter(
                x=times_grid,
                y=surv_mat[idx],
                mode="lines",
                name=label,
                line=dict(color=palette[idx % len(palette)], width=2.5),
            )
        )
    fig_surv.add_hline(y=0.5, line_dash="dash", line_color="#94a3b8", annotation_text="Median (0.50)")
    fig_surv.update_layout(
        xaxis_title="Time Since Filing (Days)",
        yaxis_title="Survival Probability S(t)",
        yaxis=dict(range=[0, 1.02]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(t=40, b=30),
    )
    st.plotly_chart(fig_surv, use_container_width=True)

    col_pred, col_coef = st.columns(2)
    with col_pred:
        st.subheader("Selected Case Survival Predictions")
        summaries = bundle.model.predict_case_summaries(
            X_sel,
            case_ids=selected_df[schema.id_column],
        )
        st.dataframe(summaries, use_container_width=True, hide_index=True)

    with col_coef:
        st.subheader("Top Cox PH Covariate Effects (log-HR)")
        top_coefs = bundle.model.get_top_coefficients(top_n=10)
        fig_coef = px.bar(
            top_coefs.sort_values("coef"),
            x="coef",
            y="feature",
            orientation="h",
            color="coef",
            color_continuous_scale=["#0d9488", "#cbd5e1", "#2563eb"],
            title="Top 10 Features by |log-Hazard Ratio|",
        )
        fig_coef.update_layout(xaxis_title="Coefficient (log-HR)", yaxis_title="", showlegend=False, margin=dict(t=40, b=20))
        st.plotly_chart(fig_coef, use_container_width=True)

    st.subheader("Survival Metric Definitions")
    st.markdown(
    """
    <div class="nt-notice">
        Model metrics are evaluated on synthetic demonstration data and do not
        establish predictive validity on real court records.
    </div>
    """,
    unsafe_allow_html=True,
    )
    st.markdown(
        "- **C-index**: Discrimination between comparable case pairs.\n"
        "- **IPCW Integrated Brier Score**: Prediction error accounting for censoring; lower is generally better over the specified evaluation interval.\n"
        "- **Hazard Ratio**: Relative hazard compared with the model's reference level.\n"
        "- **Survival Probability**: Estimated probability that disposal has not occurred by a specified time.\n"
        "- **Median Predicted Survival**: Estimated time at which predicted survival reaches 0.5, if it reaches that level within the supported prediction range."
    )

    st.subheader("Proportional Hazards (PH) Assumption Diagnostics (Approximate Schoenfeld Diagnostic)")
    st.markdown(
        "**What this checks:** The proportional hazards assumption means covariate hazard ratios remain constant over time. "
        "Schoenfeld residuals measure the difference between observed and expected covariate values at each event time. "
        "A **potential violation** suggests a covariate's effect may vary over time (remedies include time-varying covariates, stratification, or non-PH models like RSF/DeepSurv/DeepHit). "
        "A **non-significant p-value is not proof that PH holds**. "
        "*Note: This is an approximate diagnostic (Pearson correlation + summed chi-square), not a standard Grambsch-Therneau global Schoenfeld test.*"
    )
    X_train_mat = bundle.preprocessor.transform(bundle.split.X_train)
    ph_diag = diagnose_proportional_hazards(
        bundle.model,
        X_train_mat,
        bundle.split.y_time_train,
        bundle.split.y_event_train,
    )

    status_labels = {
        "no_detected_violation": ("No Detected Violation", "nt-badge-trained"),
        "potential_violation": ("Potential Violation", "nt-badge-synthetic"),
        "diagnostic_unavailable": ("Diagnostic Unavailable", "nt-badge-unimpl"),
    }
    s_label, s_cls = status_labels[ph_diag.status]
    st.markdown(f'<span class="nt-badge {s_cls}">PH STATUS: {s_label.upper()}</span>', unsafe_allow_html=True)
    st.caption(ph_diag.interpretation)

    d1, d2, d3 = st.columns(3)
    with d1:
        st.metric("Global Chi-Square", f"{ph_diag.global_chi2:.2f}" if ph_diag.global_chi2 is not None else "N/A")
    with d2:
        st.metric("Degrees of Freedom", f"{ph_diag.global_df}")
    with d3:
        st.metric("Global p-value", f"{ph_diag.global_p_value:.4g}" if ph_diag.global_p_value is not None else "N/A")

    if ph_diag.feature_names and len(ph_diag.event_times) > 0:
        selected_feat = st.selectbox("Inspect Schoenfeld Residual Trend for Feature", ph_diag.feature_names)
        f_idx = ph_diag.feature_names.index(selected_feat)
        res_vals = ph_diag.schoenfeld_residuals[:, f_idx]

        # Downsample scatter for responsive rendering; compute binned mean trend
        step = max(1, len(ph_diag.event_times) // 800)
        fig_res = go.Figure()
        fig_res.add_trace(
            go.Scatter(
                x=ph_diag.event_times[::step],
                y=res_vals[::step],
                mode="markers",
                name="Schoenfeld Residuals",
                marker=dict(color=PRIMARY_BLUE, size=4, opacity=0.35),
            )
        )
        n_bins = min(15, max(3, len(ph_diag.event_times) // 50))
        bins = np.linspace(float(ph_diag.event_times.min()), float(ph_diag.event_times.max()), n_bins + 1)
        bin_centers, bin_means = [], []
        for b in range(n_bins):
            mask = (ph_diag.event_times >= bins[b]) & (ph_diag.event_times <= bins[b + 1])
            if np.any(mask):
                bin_centers.append(0.5 * (bins[b] + bins[b + 1]))
                bin_means.append(float(np.mean(res_vals[mask])))
        if bin_centers:
            fig_res.add_trace(
                go.Scatter(
                    x=bin_centers,
                    y=bin_means,
                    mode="lines+markers",
                    name="Binned Mean Trend",
                    line=dict(color=ACCENT_TEAL, width=2.5),
                )
            )
        fig_res.add_hline(y=0.0, line_dash="dash", line_color="#94a3b8")
        fig_res.update_layout(
            title=f"Schoenfeld Residuals Over Time — {selected_feat}",
            xaxis_title="Event Time (Days)",
            yaxis_title="Schoenfeld Residual",
            margin=dict(t=45, b=25),
        )
        st.plotly_chart(fig_res, use_container_width=True)

    with st.expander("Feature-Level PH Diagnostics & Limitations"):
        st.dataframe(feature_diagnostics_to_frame(ph_diag), use_container_width=True, hide_index=True)
        for lim in ph_diag.limitations:
            st.markdown(f"- {lim}")


# ---------------------------------------------------------------------------
# 4. Top-K Prioritization Workbench
# ---------------------------------------------------------------------------
def render_prioritization_page() -> None:
    df, schema, is_synthetic, dataset_name, bundle = get_active_state()
    render_dataset_banner(is_synthetic, dataset_name)
    st.title("Top-K Prioritization Workbench")
    st.markdown(f'<div class="nt-notice">{html.escape(ILLUSTRATIVE_POLICY_DISCLAIMER)}</div>', unsafe_allow_html=True)

    c_k, c_w1, c_w2, c_w3, c_w4 = st.columns(5)
    with c_k:
        top_k = st.number_input("Top-K", min_value=1, max_value=100, value=10, step=1)
    with c_w1:
        w_delay = st.slider("Delay Risk (S 365d)", 0.0, 1.0, 0.35, 0.05)
    with c_w2:
        w_urg = st.slider("Urgency Flag", 0.0, 1.0, 0.30, 0.05)
    with c_w3:
        w_adj = st.slider("Adjournments", 0.0, 1.0, 0.20, 0.05)
    with c_w4:
        w_age = st.slider("Case Age (Days)", 0.0, 1.0, 0.15, 0.05)

    if (w_delay + w_urg + w_adj + w_age) <= 0:
        st.warning("At least one policy weight must be greater than 0.")
        return

    weights = PolicyWeights(
        prolonged_delay_risk=w_delay,
        urgency_flag=w_urg,
        adjournment_burden=w_adj,
        case_age=w_age,
    )
    prio_cfg = PrioritizationConfig(top_k=int(top_k), weights=weights)

    eligible_df = filter_eligible_pending_cases(df, prio_cfg.eligibility)
    if eligible_df.empty:
        st.warning("No eligible pending cases found in the active dataset.")
        return

    predictor_cols = list(bundle.split.active_numerical_features + bundle.split.active_categorical_features)
    X_elig = bundle.preprocessor.transform(eligible_df[predictor_cols])
    eligible_df[prio_cfg.model_delay_column] = bundle.model.predict_conditional_survival(
        X_elig,
        elapsed_days=eligible_df[prio_cfg.eligibility.duration_column].to_numpy(dtype=float),
        horizon_days=365.0,
    )

    scored_df = compute_priority_scores(eligible_df, prio_cfg)
    shortlist_df = rank_and_select_top_k(scored_df, top_k=int(top_k), config=prio_cfg)

    st.caption(f"Eligible pending cases: {len(eligible_df):,} | Shortlist size: {len(shortlist_df)}")
    st.markdown(
        "**Score Breakdown Guide** *(illustrative weights, not approved judicial policy; human review is required)*:\n"
        "- **Continued Pendency Probability** $P(T > a + 365 \\mid T > a, X)$: Model-derived probability of remaining undisposed for another 365 days given elapsed pendency $a$ (distinct from administrative urgency).\n"
        "- **Urgency Flag**: Illustrative binary urgency indicator.\n"
        "- **Adjournment Burden**: Normalized adjournment count.\n"
        "- **Case Age**: Normalized elapsed pendency duration in days."
    )

    # Stacked bar chart of score breakdown
    fig_prio = go.Figure()
    contrib_specs = [
        ("contrib_delay_risk", "Prolonged Delay Risk", PRIMARY_BLUE),
        ("contrib_urgency", "Urgency Flag", ACCENT_TEAL),
        ("contrib_adjournments", "Adjournment Burden", "#d97706"),
        ("contrib_case_age", "Case Age", "#64748b"),
    ]
    for col_name, label, color in contrib_specs:
        fig_prio.add_trace(
            go.Bar(
                y=shortlist_df[schema.id_column],
                x=shortlist_df[col_name],
                name=label,
                orientation="h",
                marker_color=color,
            )
        )
    fig_prio.update_layout(
        barmode="stack",
        title="Priority Score Breakdown (Top-K Ranked Shortlist)",
        xaxis_title="Weighted Priority Score",
        yaxis=dict(autorange="reversed"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(t=55, b=30),
    )
    st.plotly_chart(fig_prio, use_container_width=True)

    display_cols = [
        c
        for c in (
            "priority_rank",
            "ddl_case_id",
            "type_name",
            "duration_days",
            "priority_score",
            "contrib_delay_risk",
            "contrib_urgency",
            "contrib_adjournments",
            "contrib_case_age",
            "human_review_status",
        )
        if c in shortlist_df.columns
    ]
    st.dataframe(shortlist_df[display_cols], use_container_width=True, hide_index=True)

    st.download_button(
        label="Download Top-K Shortlist CSV",
        data=shortlist_df.to_csv(index=False).encode("utf-8"),
        file_name="nyayatriage_top_k_shortlist.csv",
        mime="text/csv",
    )


# ---------------------------------------------------------------------------
# 5. Individual Case Explorer
# ---------------------------------------------------------------------------
def render_case_explorer_page() -> None:
    df, schema, is_synthetic, dataset_name, bundle = get_active_state()
    render_dataset_banner(is_synthetic, dataset_name)
    st.title("Individual Case Explorer")
    st.caption("Inspect a single case's attributes, Cox PH survival curve, and prioritization explanation.")

    status_filter = st.radio("Filter Cases", ["Pending Only (event=0)", "All Cases"], horizontal=True)
    pool = df[df[schema.event_column] == 0] if status_filter.startswith("Pending") else df
    if pool.empty:
        st.warning("No cases match the selected filter.")
        return

    case_ids = pool[schema.id_column].astype(str).tolist()
    selected_id = st.selectbox("Select Case ID", case_ids[:500])
    case_row = pool[pool[schema.id_column].astype(str) == selected_id].iloc[[0]]

    predictor_cols = list(bundle.split.active_numerical_features + bundle.split.active_categorical_features)
    X_case = bundle.preprocessor.transform(case_row[predictor_cols])
    summary = bundle.model.predict_case_summaries(X_case, case_ids=[selected_id]).iloc[0]
    times_grid, surv_curve = bundle.model.predict_survival_function(X_case)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Case Type", str(case_row.iloc[0].get("type_name", "N/A")), f"Duration: {int(case_row.iloc[0][schema.duration_column])}d")
    with c2:
        render_kpi_card("Hazard Ratio", f"{summary['hazard_ratio']:.3f}", f"Log-Hazard: {summary['log_hazard_score']:.3f}")
    with c3:
        med = "Not reached" if pd.isna(summary["median_survival_days"]) else f"{summary['median_survival_days']:.0f} days"
        render_kpi_card("Median Pred. Survival", med, f"S(365d): {summary['surv_prob_365d']:.3f}")
    with c4:
        status_txt = "Pending (Censored)" if int(case_row.iloc[0][schema.event_column]) == 0 else "Disposed"
        render_kpi_card("Observed Status", status_txt, "Human review required" if status_txt.startswith("Pending") else "Closed")

    fig_case = go.Figure()
    fig_case.add_trace(
        go.Scatter(
            x=times_grid,
            y=surv_curve[0],
            mode="lines",
            name=selected_id,
            line=dict(color=PRIMARY_BLUE, width=3),
            fill="tozeroy",
            fillcolor="rgba(37, 99, 235, 0.08)",
        )
    )
    fig_case.add_hline(y=0.5, line_dash="dash", line_color="#94a3b8")
    fig_case.update_layout(
        title=f"Predicted Survival Curve S(t | x) — {selected_id}",
        xaxis_title="Time Since Filing (Days)",
        yaxis_title="Survival Probability S(t)",
        yaxis=dict(range=[0, 1.02]),
        margin=dict(t=45, b=25),
    )
    st.plotly_chart(fig_case, use_container_width=True)

    st.subheader("Case Record Details")
    st.dataframe(case_row.T.rename(columns={case_row.index[0]: "Value"}), use_container_width=True)


# ---------------------------------------------------------------------------
# 6. System Methodology and Limitations
# ---------------------------------------------------------------------------
def render_methodology_page() -> None:
    _, _, is_synthetic, dataset_name, _ = get_active_state()
    render_dataset_banner(is_synthetic, dataset_name)
    st.title("System Methodology and Limitations")

    st.markdown(
        """
        ### 1. Right-Censoring & Survival Formulation
        - Judicial cases that remain **pending** at the observation cutoff (`2020-09-30` in the synthetic dataset) are **right-censored** (`event = 0`).
        - Excluding pending cases would introduce severe selection bias; survival analysis models time-to-disposal $T$ while properly accounting for censoring.
        - Target-leaking fields (`disp_name`, `date_of_decision`, `date_next_list`, `date_first_list`, `date_last_list`, `date_of_filing`) and identifiers (`ddl_case_id`, `dist_code`, `court_no`) are strictly excluded from model predictors.

        ### 2. Candidate Survival Models
        - **Cox Proportional Hazards (Cox PH)**: Implemented and trained using L2-regularized Breslow partial likelihood (`L-BFGS-B`) with Breslow baseline hazard estimation.
        - **Random Survival Forest (RSF)**: Not yet implemented (`metrics = null`).
        - **DeepSurv**: Not yet implemented (`metrics = null`).
        - **DeepHit**: Not yet implemented (`metrics = null`).

        ### 3. Fixed Top-K Prioritization & Human-in-the-Loop Review
        - Prioritization is **strictly separated** from survival modelling.
        - **High disposal hazard is NOT equated with high administrative priority.** Instead, the prioritization layer uses predicted prolonged-delay risk $S(365\\text{d})$ alongside illustrative urgency, adjournment, and case-age factors.
        - All policy weights and urgency flags are **illustrative demonstration parameters**, not approved operational policy.
        - Deterministic tie-breaking (`priority_score` desc → `duration_days` desc → `adjournments` desc → `ddl_case_id` asc) produces a reproducible Top-K shortlist, with **human review as the final step**.

        ### 4. Current Limitations
        - The default dataset is **100% synthetic** and does not represent empirical Indian judicial statistics.
        - Cox PH assumes proportional hazards across covariates; non-proportional effects are not yet modeled by RSF/DeepSurv/DeepHit.
        """
    )
