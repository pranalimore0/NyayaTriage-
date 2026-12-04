"""Eligibility filtering, normalization, scoring, and Top-K ranking logic.

This module is intentionally decoupled from survival model training. It accepts
model-derived delay risk (e.g. predicted survival probability at 365 days,
where higher S(365d) indicates higher risk of prolonged pendency without
intervention) as a separate input alongside illustrative urgency factors.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from nyayatriage.prioritization.config import (
    EligibilityConfig,
    ILLUSTRATIVE_POLICY_DISCLAIMER,
    PolicyWeights,
    PrioritizationConfig,
)


def filter_eligible_pending_cases(
    df: pd.DataFrame,
    eligibility: EligibilityConfig | None = None,
) -> pd.DataFrame:
    """Select eligible pending cases only (event == 0, positive duration, valid ID)."""
    cfg = eligibility or EligibilityConfig()
    required = {cfg.id_column, cfg.event_column, cfg.duration_column}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required eligibility columns: {sorted(missing)}")

    mask = (
        df[cfg.id_column].notna()
        & (df[cfg.event_column] == 0)
        & df[cfg.duration_column].notna()
        & (df[cfg.duration_column] >= cfg.min_pendency_days)
    )
    return df.loc[mask].copy().reset_index(drop=True)


def min_max_normalize(values: pd.Series) -> pd.Series:
    """Normalize a numeric series to [0, 1] using finite observations only.

    Imputation policy:
        Non-numeric, NaN, and infinite (+/-inf) entries are excluded when
        computing min/max bounds and are explicitly imputed to 0.0 after
        normalization (contributing 0.0 to the weighted priority score).
        Constant-valued or all-missing columns also return 0.0.
    """
    arr = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    finite_mask = np.isfinite(arr)
    if not np.any(finite_mask):
        return pd.Series(np.zeros(len(arr), dtype=float), index=values.index)

    valid = arr[finite_mask]
    v_min = float(np.min(valid))
    v_max = float(np.max(valid))
    span = v_max - v_min
    if span <= 0.0:
        return pd.Series(np.zeros(len(arr), dtype=float), index=values.index)

    out = np.zeros(len(arr), dtype=float)
    out[finite_mask] = np.clip((valid - v_min) / span, 0.0, 1.0)
    return pd.Series(out, index=values.index)


def compute_priority_scores(
    eligible_df: pd.DataFrame,
    config: PrioritizationConfig,
) -> pd.DataFrame:
    """Compute normalized inputs, weighted contributions, and total priority score.

    Note: Higher disposal hazard is NOT equated with higher priority. Instead,
    `model_delay_column` (e.g. S(365d)) represents prolonged-delay risk.
    """
    if eligible_df.empty:
        return eligible_df.copy()

    df = eligible_df.copy()
    w: PolicyWeights = config.weights.normalized()

    if config.model_delay_column in df.columns:
        delay_raw = df[config.model_delay_column]
    elif "surv_prob_365d" in df.columns:
        delay_raw = df["surv_prob_365d"]
    else:
        delay_raw = pd.Series(0.0, index=df.index)
    urgency_raw = (
        df[config.urgency_column]
        if config.urgency_column in df.columns
        else pd.Series(0.0, index=df.index)
    )
    adj_raw = (
        df[config.adjournment_column]
        if config.adjournment_column in df.columns
        else pd.Series(0.0, index=df.index)
    )
    age_raw = df[config.eligibility.duration_column]

    df["norm_delay_risk"] = min_max_normalize(delay_raw)
    df["norm_urgency"] = min_max_normalize(urgency_raw)
    df["norm_adjournments"] = min_max_normalize(adj_raw)
    df["norm_case_age"] = min_max_normalize(age_raw)

    df["contrib_delay_risk"] = w.prolonged_delay_risk * df["norm_delay_risk"]
    df["contrib_urgency"] = w.urgency_flag * df["norm_urgency"]
    df["contrib_adjournments"] = w.adjournment_burden * df["norm_adjournments"]
    df["contrib_case_age"] = w.case_age * df["norm_case_age"]

    df["priority_score"] = (
        df["contrib_delay_risk"]
        + df["contrib_urgency"]
        + df["contrib_adjournments"]
        + df["contrib_case_age"]
    )
    df["human_review_status"] = "PENDING_HUMAN_REVIEW"
    df["policy_notice"] = ILLUSTRATIVE_POLICY_DISCLAIMER
    return df


def rank_and_select_top_k(
    scored_df: pd.DataFrame,
    top_k: int,
    config: PrioritizationConfig | None = None,
) -> pd.DataFrame:
    """Apply deterministic tie-breaking and select the Top-K ranked shortlist.

    Tie-breaking order:
      1. priority_score (descending)
      2. duration_days (descending — older pending cases first)
      3. adjournment_count (descending, if present)
      4. ddl_case_id (ascending — deterministic lexicographical tie-breaker)
    """
    if top_k <= 0:
        raise ValueError("top_k must be a positive integer.")
    if scored_df.empty:
        return scored_df.copy()

    cfg = config or PrioritizationConfig(top_k=top_k)
    sort_cols = ["priority_score", cfg.eligibility.duration_column]
    ascending = [False, False]

    if cfg.adjournment_column in scored_df.columns:
        sort_cols.append(cfg.adjournment_column)
        ascending.append(False)

    sort_cols.append(cfg.eligibility.id_column)
    ascending.append(True)

    ranked = scored_df.sort_values(
        by=sort_cols,
        ascending=ascending,
        kind="mergesort",
    ).reset_index(drop=True)

    shortlist = ranked.head(top_k).copy()
    shortlist.insert(0, "priority_rank", np.arange(1, len(shortlist) + 1, dtype=int))
    return shortlist


def export_shortlist_csv(shortlist_df: pd.DataFrame, output_path: Path) -> Path:
    """Export the ranked Top-K shortlist to CSV."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    shortlist_df.to_csv(output_path, index=False)
    return output_path


def format_score_breakdown(shortlist_df: pd.DataFrame) -> str:
    """Format a human-readable score breakdown table for console display."""
    if shortlist_df.empty:
        return "No eligible pending cases found."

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
    return shortlist_df[display_cols].to_string(index=False)
