"""Schoenfeld residual proportional-hazards (PH) assumption diagnostics.

Implements per-event Schoenfeld residuals consistent with the Breslow tied-event
partial likelihood in `CoxPHModel`, feature-level time-correlation tests, and a
global chi-square diagnostic with explicit validity guards.

Important interpretation notice:
    A non-significant test (p >= alpha) indicates no statistically detected
    violation in the observed sample; it is NOT proof that the proportional
    hazards assumption holds.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from scipy import stats

from nyayatriage.survival.cox_ph import CoxPHModel

PHStatus = Literal["no_detected_violation", "potential_violation", "diagnostic_unavailable"]


@dataclass(frozen=True)
class FeaturePHDiagnostic:
    """Feature-level Schoenfeld residual PH diagnostic."""

    feature: str
    correlation: float | None
    p_value: float | None
    status: PHStatus
    note: str


@dataclass(frozen=True)
class GlobalPHDiagnostic:
    """Global and per-feature PH diagnostic report."""

    status: PHStatus
    global_chi2: float | None
    global_df: int
    global_p_value: float | None
    n_events: int
    n_unique_event_times: int
    alpha: float
    event_times: np.ndarray
    schoenfeld_residuals: np.ndarray
    feature_names: list[str]
    feature_diagnostics: list[FeaturePHDiagnostic]
    interpretation: str
    limitations: list[str]


def compute_schoenfeld_residuals(
    model: CoxPHModel,
    X: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-event Schoenfeld residuals consistent with Breslow ties.

    For each observed event i at time t_k, the residual is:
        r_i = X_i - E[X | R_k]
    where E[X | R_k] is the risk-set weighted mean using exp(X @ beta).

    Returns:
        (event_times, residuals) sorted by event_times ascending.
    """
    model._check_is_fitted()
    assert model.coef_ is not None

    X_arr = np.asarray(X, dtype=float)
    t_arr = np.asarray(time, dtype=float)
    e_arr = np.asarray(event, dtype=int)

    order = np.argsort(t_arr, kind="mergesort")
    X_s = X_arr[order]
    t_s = t_arr[order]
    e_s = e_arr[order]

    event_mask = e_s == 1
    if not np.any(event_mask):
        return np.empty(0, dtype=float), np.empty((0, X_arr.shape[1]), dtype=float)

    eta = X_s @ model.coef_
    eta_max = float(np.max(eta))
    exp_eta = np.exp(np.clip(eta - eta_max, -50.0, 50.0))

    rev_sum_exp = np.cumsum(exp_eta[::-1])[::-1]
    rev_sum_X_exp = np.cumsum((X_s * exp_eta[:, None])[::-1], axis=0)[::-1]

    event_times = t_s[event_mask]
    # Risk set for any event at t_k starts at the first index where t_s >= t_k
    risk_start = np.searchsorted(t_s, event_times, side="left")
    risk_sums = np.maximum(rev_sum_exp[risk_start], 1e-300)
    expected_X = rev_sum_X_exp[risk_start] / risk_sums[:, None]

    residuals = X_s[event_mask] - expected_X
    return event_times, residuals


def diagnose_proportional_hazards(
    model: CoxPHModel,
    X: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
    alpha: float = 0.05,
    min_events: int = 10,
) -> GlobalPHDiagnostic:
    """Run feature-level and global Schoenfeld residual PH diagnostics."""
    model._check_is_fitted()
    feature_names = list(model.feature_names_)
    event_times, residuals = compute_schoenfeld_residuals(model, X, time, event)

    n_events = int(len(event_times))
    n_unique = int(len(np.unique(event_times))) if n_events > 0 else 0
    limitations = [
        "Approximate diagnostic: uses feature-level Pearson correlation with rank-transformed event times and a summed chi-square statistic rather than a standard Grambsch-Therneau global Schoenfeld test.",
        "Tests linear correlation with rank-transformed event times; non-linear time-varying effects may be missed.",
        "Non-significant p-values do NOT prove that the proportional hazards assumption holds.",
        "L2-penalized Cox PH coefficients may slightly attenuate residual variance.",
    ]

    if n_events < min_events or n_unique < 3:
        feat_diags = [
            FeaturePHDiagnostic(
                feature=fname,
                correlation=None,
                p_value=None,
                status="diagnostic_unavailable",
                note=f"Insufficient events (n_events={n_events}, unique_times={n_unique}).",
            )
            for fname in feature_names
        ]
        return GlobalPHDiagnostic(
            status="diagnostic_unavailable",
            global_chi2=None,
            global_df=0,
            global_p_value=None,
            n_events=n_events,
            n_unique_event_times=n_unique,
            alpha=alpha,
            event_times=event_times,
            schoenfeld_residuals=residuals,
            feature_names=feature_names,
            feature_diagnostics=feat_diags,
            interpretation="Diagnostic unavailable due to insufficient observed events.",
            limitations=limitations,
        )

    # Rank-transformed event time (robust to skewed durations)
    time_rank = stats.rankdata(event_times, method="average")
    feat_diags: list[FeaturePHDiagnostic] = []
    chi2_terms: list[float] = []

    for j, fname in enumerate(feature_names):
        col_res = residuals[:, j]
        if not np.all(np.isfinite(col_res)) or float(np.std(col_res)) < 1e-12:
            feat_diags.append(
                FeaturePHDiagnostic(
                    feature=fname,
                    correlation=None,
                    p_value=None,
                    status="diagnostic_unavailable",
                    note="Constant or non-finite residuals; diagnostic unavailable.",
                )
            )
            continue

        r_val, p_val = stats.pearsonr(time_rank, col_res)
        r_float = float(r_val)
        p_float = float(p_val)
        # Approximate 1-df chi-square statistic from Pearson correlation: z^2 ~ (n - 2) * r^2 / (1 - r^2)
        denom = max(1.0 - r_float * r_float, 1e-12)
        chi2_j = (n_events - 2) * (r_float * r_float) / denom
        chi2_terms.append(chi2_j)

        f_status: PHStatus = "potential_violation" if p_float < alpha else "no_detected_violation"
        f_note = (
            f"Potential time-varying effect (p={p_float:.4g} < {alpha})."
            if f_status == "potential_violation"
            else f"No detected violation (p={p_float:.4g} >= {alpha}); not proof of PH."
        )
        feat_diags.append(
            FeaturePHDiagnostic(
                feature=fname,
                correlation=r_float,
                p_value=p_float,
                status=f_status,
                note=f_note,
            )
        )

    if not chi2_terms:
        return GlobalPHDiagnostic(
            status="diagnostic_unavailable",
            global_chi2=None,
            global_df=0,
            global_p_value=None,
            n_events=n_events,
            n_unique_event_times=n_unique,
            alpha=alpha,
            event_times=event_times,
            schoenfeld_residuals=residuals,
            feature_names=feature_names,
            feature_diagnostics=feat_diags,
            interpretation="No testable features with non-zero residual variance.",
            limitations=limitations,
        )

    global_chi2 = float(np.sum(chi2_terms))
    global_df = len(chi2_terms)
    global_p = float(stats.chi2.sf(global_chi2, df=global_df))

    any_feature_violation = any(fd.status == "potential_violation" for fd in feat_diags)
    if global_p < alpha or any_feature_violation:
        overall_status: PHStatus = "potential_violation"
        interp = (
            f"Approximate diagnostic: potential proportional-hazards violation detected (approx. global p={global_p:.4g}). "
            "Consider time-varying covariates, stratification, or non-PH models."
        )
    else:
        overall_status = "no_detected_violation"
        interp = (
            f"Approximate diagnostic: no proportional-hazards violation detected (approx. global p={global_p:.4g} >= {alpha}). "
            "Note: non-significance does NOT prove that the PH assumption holds."
        )

    return GlobalPHDiagnostic(
        status=overall_status,
        global_chi2=global_chi2,
        global_df=global_df,
        global_p_value=global_p,
        n_events=n_events,
        n_unique_event_times=n_unique,
        alpha=alpha,
        event_times=event_times,
        schoenfeld_residuals=residuals,
        feature_names=feature_names,
        feature_diagnostics=feat_diags,
        interpretation=interp,
        limitations=limitations,
    )


def feature_diagnostics_to_frame(diag: GlobalPHDiagnostic) -> pd.DataFrame:
    """Convert feature-level PH diagnostics to a DataFrame for display."""
    return pd.DataFrame(
        [
            {
                "feature": fd.feature,
                "correlation_with_time": fd.correlation,
                "p_value": fd.p_value,
                "status": fd.status,
                "note": fd.note,
            }
            for fd in diag.feature_diagnostics
        ]
    )
