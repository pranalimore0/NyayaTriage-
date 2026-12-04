"""Cox Proportional Hazards survival model (Breslow partial likelihood)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from nyayatriage.survival.config import CoxPHConfig


@dataclass
class CoxFitResult:
    """Optimization diagnostics from fitting CoxPHModel."""

    converged: bool
    n_iter: int
    neg_log_partial_likelihood: float
    message: str


class CoxPHModel:
    """Regularized Cox Proportional Hazards model with Breslow baseline hazard."""

    def __init__(self, config: CoxPHConfig | None = None) -> None:
        self.config = config or CoxPHConfig()
        self.coef_: np.ndarray | None = None
        self.feature_names_: list[str] = []
        self.baseline_times_: np.ndarray | None = None
        self.baseline_cum_hazard_: np.ndarray | None = None
        self.baseline_survival_: np.ndarray | None = None
        self.fit_result_: CoxFitResult | None = None

    def fit(
        self,
        X: np.ndarray,
        time: np.ndarray,
        event: np.ndarray,
        feature_names: list[str] | None = None,
    ) -> CoxPHModel:
        """Fit Cox PH coefficients and Breslow baseline cumulative hazard."""
        X_arr = np.asarray(X, dtype=float)
        t_arr = np.asarray(time, dtype=float)
        e_arr = np.asarray(event, dtype=int)

        if X_arr.ndim != 2:
            raise ValueError("X must be a 2D array.")
        if len(t_arr) != X_arr.shape[0] or len(e_arr) != X_arr.shape[0]:
            raise ValueError("X, time, and event must have matching lengths.")
        if np.any(t_arr <= 0):
            raise ValueError("All survival durations must be strictly positive.")

        n_events = int(np.sum(e_arr == 1))
        if n_events == 0:
            raise ValueError("Cannot fit Cox PH model with zero observed events.")

        self.feature_names_ = (
            list(feature_names)
            if feature_names is not None
            else [f"x_{i}" for i in range(X_arr.shape[1])]
        )

        # Sort ascending by observed time so risk sets are contiguous suffixes.
        order = np.argsort(t_arr, kind="mergesort")
        X_sorted = X_arr[order]
        t_sorted = t_arr[order]
        e_sorted = e_arr[order]

        event_times_all = t_sorted[e_sorted == 1]
        unique_event_times, event_counts = np.unique(event_times_all, return_counts=True)
        # First index in t_sorted where t_sorted >= unique_event_times[k]
        risk_start_idx = np.searchsorted(t_sorted, unique_event_times, side="left")

        # Sum of covariates for events at each unique event time
        n_unique = len(unique_event_times)
        n_features = X_sorted.shape[1]
        event_X_sums = np.zeros((n_unique, n_features), dtype=float)
        event_positions = np.searchsorted(unique_event_times, t_sorted[e_sorted == 1])
        np.add.at(event_X_sums, event_positions, X_sorted[e_sorted == 1])

        penalizer = float(self.config.l2_penalizer)

        def objective_and_grad(beta: np.ndarray) -> tuple[float, np.ndarray]:
            eta = X_sorted @ beta
            eta_max = float(np.max(eta))
            exp_eta = np.exp(np.clip(eta - eta_max, -50.0, 50.0))

            rev_sum_exp = np.cumsum(exp_eta[::-1])[::-1]
            rev_sum_X_exp = np.cumsum((X_sorted * exp_eta[:, None])[::-1], axis=0)[::-1]

            risk_sums = rev_sum_exp[risk_start_idx]
            risk_X_sums = rev_sum_X_exp[risk_start_idx]

            log_risk = eta_max + np.log(np.maximum(risk_sums, 1e-300))
            ll = float(np.sum(event_X_sums @ beta - event_counts * log_risk))
            neg_ll = -ll / n_events + 0.5 * penalizer * float(np.dot(beta, beta))

            expected_X = risk_X_sums / np.maximum(risk_sums[:, None], 1e-300)
            grad_ll = np.sum(event_X_sums - event_counts[:, None] * expected_X, axis=0)
            grad = -grad_ll / n_events + penalizer * beta
            return neg_ll, grad

        init_beta = np.zeros(n_features, dtype=float)
        opt = minimize(
            objective_and_grad,
            init_beta,
            method="L-BFGS-B",
            jac=True,
            options={
                "maxiter": self.config.max_iter,
                "ftol": self.config.tol,
                "gtol": self.config.tol,
            },
        )

        self.coef_ = np.asarray(opt.x, dtype=float)
        self.fit_result_ = CoxFitResult(
            converged=bool(opt.success),
            n_iter=int(opt.nit),
            neg_log_partial_likelihood=float(opt.fun),
            message=str(opt.message),
        )

        # Breslow baseline cumulative hazard H0(t)
        eta_hat = X_sorted @ self.coef_
        eta_shift = float(np.max(eta_hat))
        exp_eta_hat = np.exp(np.clip(eta_hat - eta_shift, -50.0, 50.0))
        rev_sum_exp_hat = np.cumsum(exp_eta_hat[::-1])[::-1]
        risk_sums_hat = rev_sum_exp_hat[risk_start_idx] * np.exp(eta_shift)

        delta_h0 = event_counts / np.maximum(risk_sums_hat, 1e-300)
        self.baseline_times_ = unique_event_times
        self.baseline_cum_hazard_ = np.cumsum(delta_h0)
        self.baseline_survival_ = np.exp(-self.baseline_cum_hazard_)
        return self

    def _check_is_fitted(self) -> None:
        if self.coef_ is None or self.baseline_times_ is None or self.baseline_cum_hazard_ is None:
            raise RuntimeError("CoxPHModel must be fitted before prediction.")

    def predict_risk_score(self, X: np.ndarray) -> np.ndarray:
        """Predict linear log-hazard score X @ beta (higher = faster disposal)."""
        self._check_is_fitted()
        X_arr = np.asarray(X, dtype=float)
        return X_arr @ self.coef_  # type: ignore[operator]

    def predict_hazard_ratio(self, X: np.ndarray) -> np.ndarray:
        """Predict relative hazard ratio exp(X @ beta)."""
        return np.exp(np.clip(self.predict_risk_score(X), -30.0, 30.0))

    def predict_survival_function(
        self,
        X: np.ndarray,
        times: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Predict individual survival probabilities S(t | x) on `times`.

        Returns:
            (times_grid, survival_matrix) where survival_matrix has shape (n_samples, len(times_grid)).
        """
        self._check_is_fitted()
        assert self.baseline_times_ is not None
        assert self.baseline_cum_hazard_ is not None

        if times is None:
            times_grid = self.baseline_times_.copy()
        else:
            times_grid = np.asarray(times, dtype=float)

        idx = np.searchsorted(self.baseline_times_, times_grid, side="right") - 1
        h0_at_times = np.where(idx >= 0, self.baseline_cum_hazard_[np.maximum(idx, 0)], 0.0)

        hr = self.predict_hazard_ratio(X)
        cum_haz = np.outer(hr, h0_at_times)
        surv = np.clip(np.exp(-cum_haz), 0.0, 1.0)
        return times_grid, surv

    def predict_conditional_survival(
        self,
        X: np.ndarray,
        elapsed_days: np.ndarray,
        horizon_days: float = 365.0,
        min_denom: float = 1e-12,
    ) -> np.ndarray:
        """Predict P(T > a + horizon | T > a, X) = S(a + horizon | X) / S(a | X).

        Safely handles zero or near-zero denominators (S(a | X) <= min_denom)
        by returning 0.0, and clamps all probabilities to [0.0, 1.0].
        """
        self._check_is_fitted()
        assert self.baseline_times_ is not None
        assert self.baseline_cum_hazard_ is not None

        a = np.asarray(elapsed_days, dtype=float)
        if a.shape[0] != np.asarray(X).shape[0]:
            raise ValueError("elapsed_days length must match number of rows in X.")

        hr = self.predict_hazard_ratio(X)

        idx_a = np.searchsorted(self.baseline_times_, a, side="right") - 1
        h0_a = np.where(idx_a >= 0, self.baseline_cum_hazard_[np.maximum(idx_a, 0)], 0.0)
        s_a = np.clip(np.exp(-hr * h0_a), 0.0, 1.0)

        idx_ah = np.searchsorted(self.baseline_times_, a + float(horizon_days), side="right") - 1
        h0_ah = np.where(idx_ah >= 0, self.baseline_cum_hazard_[np.maximum(idx_ah, 0)], 0.0)
        s_ah = np.clip(np.exp(-hr * h0_ah), 0.0, 1.0)

        cond_surv = np.where(s_a > min_denom, s_ah / np.maximum(s_a, min_denom), 0.0)
        return np.clip(cond_surv, 0.0, 1.0)

    def predict_median_survival_time(self, X: np.ndarray) -> np.ndarray:
        """Estimate median survival time (first t where S(t | x) <= 0.5), or NaN if unreached."""
        times_grid, surv = self.predict_survival_function(X)
        medians = np.full(surv.shape[0], np.nan, dtype=float)
        for i in range(surv.shape[0]):
            crossed = np.where(surv[i] <= 0.5)[0]
            if len(crossed) > 0:
                medians[i] = float(times_grid[crossed[0]])
        return medians

    def predict_case_summaries(
        self,
        X: np.ndarray,
        case_ids: pd.Series | list[str],
        horizons_days: tuple[int, ...] = (180, 365, 730, 1095),
    ) -> pd.DataFrame:
        """Generate structured individual survival predictions for cases."""
        risk_scores = self.predict_risk_score(X)
        hazard_ratios = self.predict_hazard_ratio(X)
        medians = self.predict_median_survival_time(X)
        _, surv_at_horizons = self.predict_survival_function(
            X, times=np.asarray(horizons_days, dtype=float)
        )

        records: dict[str, Any] = {
            "case_id": list(case_ids),
            "log_hazard_score": risk_scores,
            "hazard_ratio": hazard_ratios,
            "median_survival_days": medians,
        }
        for col_idx, horizon in enumerate(horizons_days):
            records[f"surv_prob_{horizon}d"] = surv_at_horizons[:, col_idx]

        return pd.DataFrame(records)

    def get_top_coefficients(self, top_n: int = 12) -> pd.DataFrame:
        """Return top coefficients sorted by absolute magnitude."""
        self._check_is_fitted()
        assert self.coef_ is not None
        df = pd.DataFrame(
            {
                "feature": self.feature_names_,
                "coef": self.coef_,
                "hazard_ratio": np.exp(np.clip(self.coef_, -30.0, 30.0)),
                "abs_coef": np.abs(self.coef_),
            }
        )
        return df.sort_values("abs_coef", ascending=False).head(top_n).drop(columns=["abs_coef"])
