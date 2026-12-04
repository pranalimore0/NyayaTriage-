"""Survival model evaluation metrics with explicit assumption and validity guards."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class EvaluationReport:
    """Validated evaluation metrics for a trained survival model."""

    c_index: float | None
    c_index_comparable_pairs: int
    integrated_brier_score: float | None
    brier_horizon_min_days: float | None
    brier_horizon_max_days: float | None
    n_eval_samples: int
    event_rate: float
    validity_notes: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "c_index": self.c_index,
            "c_index_comparable_pairs": self.c_index_comparable_pairs,
            "integrated_brier_score": self.integrated_brier_score,
            "brier_horizon_min_days": self.brier_horizon_min_days,
            "brier_horizon_max_days": self.brier_horizon_max_days,
            "n_eval_samples": self.n_eval_samples,
            "event_rate": self.event_rate,
            "validity_notes": list(self.validity_notes),
        }


def compute_harrell_c_index(
    event_times: np.ndarray,
    event_observed: np.ndarray,
    risk_scores: np.ndarray,
) -> tuple[float | None, int, str | None]:
    """Compute Harrell's Concordance Index for right-censored survival data.

    Higher `risk_scores` indicates higher hazard (shorter expected survival time).
    """
    t = np.asarray(event_times, dtype=float)
    e = np.asarray(event_observed, dtype=int)
    r = np.asarray(risk_scores, dtype=float)

    if len(t) != len(e) or len(t) != len(r):
        raise ValueError("event_times, event_observed, and risk_scores must have equal length.")
    if np.any(np.isnan(r)) or np.any(np.isinf(r)):
        return None, 0, "C-index skipped: risk scores contain NaN or Inf."

    concordant = 0.0
    comparable = 0

    # Vectorized over event indices i where e[i] == 1
    event_indices = np.where(e == 1)[0]
    for i in event_indices:
        # Pair (i, j) is comparable if t[i] < t[j], or (t[i] == t[j] and e[j] == 0)
        valid_j = (t > t[i]) | ((t == t[i]) & (e == 0))
        if not np.any(valid_j):
            continue
        r_j = r[valid_j]
        comparable += int(r_j.size)
        concordant += float(np.sum(r[i] > r_j)) + 0.5 * float(np.sum(r[i] == r_j))

    if comparable == 0:
        return None, 0, "C-index undefined: zero comparable pairs."

    return float(concordant / comparable), comparable, None


def compute_kaplan_meier(
    times: np.ndarray,
    events: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Kaplan-Meier survival curve (step times, survival probabilities)."""
    t = np.asarray(times, dtype=float)
    e = np.asarray(events, dtype=int)

    order = np.argsort(t, kind="mergesort")
    t_s = t[order]
    e_s = e[order]

    unique_times = np.unique(t_s)
    surv_probs = np.ones(len(unique_times), dtype=float)
    running = 1.0
    n_total = len(t_s)

    for idx, ut in enumerate(unique_times):
        at_risk = n_total - int(np.searchsorted(t_s, ut, side="left"))
        d = int(np.sum((t_s == ut) & (e_s == 1)))
        if at_risk > 0 and d > 0:
            running *= 1.0 - d / at_risk
        surv_probs[idx] = running

    return unique_times, surv_probs


def _eval_step_function(step_times: np.ndarray, step_values: np.ndarray, query_times: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(step_times, query_times, side="right") - 1
    return np.where(idx >= 0, step_values[np.maximum(idx, 0)], 1.0)


def compute_integrated_brier_score(
    train_times: np.ndarray,
    train_events: np.ndarray,
    test_times: np.ndarray,
    test_events: np.ndarray,
    surv_preds: np.ndarray,
    times_grid: np.ndarray,
    min_censoring_surv: float = 0.05,
) -> tuple[float | None, float | None, float | None, str | None]:
    """Compute IPCW Integrated Brier Score on a valid time grid where G(t) >= min_censoring_surv."""
    if surv_preds.shape != (len(test_times), len(times_grid)):
        raise ValueError("surv_preds shape must match (len(test_times), len(times_grid)).")
    if np.any(np.isnan(surv_preds)) or np.any(surv_preds < 0.0) or np.any(surv_preds > 1.0):
        return None, None, None, "IBS skipped: survival probabilities outside [0, 1] or NaN."

    # Censoring survival function G(t) = P(C > t) estimated on training set (censoring event = 1 - event)
    cens_times, cens_surv = compute_kaplan_meier(train_times, 1 - train_events)

    g_at_grid = _eval_step_function(cens_times, cens_surv, times_grid)
    valid_mask = g_at_grid >= min_censoring_surv
    if np.sum(valid_mask) < 2:
        return None, None, None, "IBS skipped: insufficient time points with valid IPCW support G(t) >= 0.05."

    valid_grid = times_grid[valid_mask]
    valid_preds = surv_preds[:, valid_mask]
    g_valid_grid = g_at_grid[valid_mask]

    # G(T_i-) for observed event times
    g_at_obs = np.maximum(
        _eval_step_function(cens_times, cens_surv, np.maximum(test_times - 1e-6, 0.0)),
        min_censoring_surv,
    )

    brier_scores = np.zeros(len(valid_grid), dtype=float)
    for k, t_k in enumerate(valid_grid):
        s_hat = valid_preds[:, k]
        # Case 1: T_i <= t_k and delta_i == 1 -> target 0, weight 1 / G(T_i-)
        case1 = (test_times <= t_k) & (test_events == 1)
        # Case 2: T_i > t_k -> target 1, weight 1 / G(t_k)
        case2 = test_times > t_k

        contrib = np.zeros(len(test_times), dtype=float)
        contrib[case1] = ((0.0 - s_hat[case1]) ** 2) / g_at_obs[case1]
        contrib[case2] = ((1.0 - s_hat[case2]) ** 2) / g_valid_grid[k]
        brier_scores[k] = float(np.mean(contrib))

    span = float(valid_grid[-1] - valid_grid[0])
    if span <= 0:
        return None, None, None, "IBS skipped: degenerate valid time span."

    ibs = float(np.trapezoid(brier_scores, valid_grid) / span) if hasattr(np, "trapezoid") else float(np.trapz(brier_scores, valid_grid) / span)
    return ibs, float(valid_grid[0]), float(valid_grid[-1]), None


def evaluate_survival_model(
    train_times: np.ndarray,
    train_events: np.ndarray,
    test_times: np.ndarray,
    test_events: np.ndarray,
    risk_scores: np.ndarray,
    surv_preds: np.ndarray,
    times_grid: np.ndarray,
) -> EvaluationReport:
    """Run all valid survival evaluation metrics and record any assumption notes."""
    notes: list[str] = []

    c_idx, comparable_pairs, c_note = compute_harrell_c_index(
        test_times, test_events, risk_scores
    )
    if c_note:
        notes.append(c_note)
    else:
        notes.append(f"Harrell's C-index computed on {comparable_pairs:,} comparable test pairs.")

    ibs, b_min, b_max, ibs_note = compute_integrated_brier_score(
        train_times=train_times,
        train_events=train_events,
        test_times=test_times,
        test_events=test_events,
        surv_preds=surv_preds,
        times_grid=times_grid,
    )
    if ibs_note:
        notes.append(ibs_note)
    else:
        notes.append(
            f"IPCW Integrated Brier Score computed over [{b_min:.0f}, {b_max:.0f}] days where G(t) >= 0.05."
        )

    return EvaluationReport(
        c_index=c_idx,
        c_index_comparable_pairs=comparable_pairs,
        integrated_brier_score=ibs,
        brier_horizon_min_days=b_min,
        brier_horizon_max_days=b_max,
        n_eval_samples=int(len(test_times)),
        event_rate=float(np.mean(test_events)),
        validity_notes=notes,
    )
