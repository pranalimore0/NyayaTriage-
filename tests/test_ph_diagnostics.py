"""Tests for Schoenfeld residual proportional-hazards diagnostics."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from nyayatriage.survival import (
    CoxPHConfig,
    CoxPHModel,
    compute_schoenfeld_residuals,
    diagnose_proportional_hazards,
)


class TestPHDiagnostics(unittest.TestCase):
    def test_ph_approximately_holds_and_model_immutable(self) -> None:
        rng = np.random.default_rng(123)
        n = 400
        X = rng.normal(size=(n, 2))
        beta_true = np.array([0.8, -0.6])
        rate = np.exp(X @ beta_true)
        t = rng.exponential(scale=1.0 / rate) * 100.0
        e = np.ones(n, dtype=int)

        model = CoxPHModel(CoxPHConfig(l2_penalizer=0.001))
        model.fit(X, t, e, feature_names=["x1", "x2"])

        coef_before = model.coef_.copy()
        h0_before = model.baseline_cum_hazard_.copy()
        risk_before = model.predict_risk_score(X).copy()

        diag = diagnose_proportional_hazards(model, X, t, e)
        self.assertEqual(diag.status, "no_detected_violation")
        self.assertIsNotNone(diag.global_p_value)
        assert diag.global_p_value is not None
        self.assertGreaterEqual(diag.global_p_value, 0.05)

        # Verify model parameters and predictions were not modified
        np.testing.assert_array_equal(model.coef_, coef_before)
        np.testing.assert_array_equal(model.baseline_cum_hazard_, h0_before)
        np.testing.assert_array_equal(model.predict_risk_score(X), risk_before)

    def test_deliberate_time_varying_effect_detected(self) -> None:
        rng = np.random.default_rng(42)
        n = 400
        x1 = rng.choice([0.0, 1.0], size=n)
        x2 = rng.normal(size=n)
        X = np.column_stack([x1, x2])

        # x1=1 has short survival early, x1=0 has long survival;
        # flip hazard by splitting into early vs late regimes
        t = np.where(
            x1 == 1.0,
            rng.uniform(1.0, 40.0, size=n),
            rng.uniform(30.0, 200.0, size=n),
        )
        # Deliberately inject late events for x1=1 so residual correlation with time is strong
        t[:40] = np.where(x1[:40] == 1.0, 250.0 + rng.uniform(0, 50, size=40), t[:40])
        e = np.ones(n, dtype=int)

        model = CoxPHModel(CoxPHConfig(l2_penalizer=0.001))
        model.fit(X, t, e, feature_names=["x_tv", "x_const_effect"])

        diag = diagnose_proportional_hazards(model, X, t, e)
        self.assertEqual(diag.status, "potential_violation")
        self.assertEqual(diag.feature_diagnostics[0].status, "potential_violation")

    def test_tied_event_times_and_constant_covariate(self) -> None:
        rng = np.random.default_rng(7)
        n = 60
        x_var = rng.normal(size=n)
        x_const = np.ones(n)
        X = np.column_stack([x_var, x_const])
        # Discrete tied event times
        t = rng.integers(1, 10, size=n).astype(float)
        e = np.ones(n, dtype=int)

        model = CoxPHModel(CoxPHConfig(l2_penalizer=0.01))
        model.fit(X, t, e, feature_names=["x_var", "x_const"])

        ev_t, res = compute_schoenfeld_residuals(model, X, t, e)
        self.assertEqual(len(ev_t), n)
        self.assertTrue(np.all(np.isfinite(res)))

        diag = diagnose_proportional_hazards(model, X, t, e)
        self.assertEqual(diag.feature_diagnostics[1].status, "diagnostic_unavailable")
        self.assertIsNone(diag.feature_diagnostics[1].p_value)

    def test_insufficient_events_returns_unavailable(self) -> None:
        X = np.array([[0.1], [0.2], [0.3], [0.4], [0.5]])
        t = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
        e = np.array([1, 1, 1, 0, 0])

        model = CoxPHModel(CoxPHConfig(l2_penalizer=0.01))
        model.fit(X, t, e, feature_names=["x1"])

        diag = diagnose_proportional_hazards(model, X, t, e, min_events=10)
        self.assertEqual(diag.status, "diagnostic_unavailable")
        self.assertIsNone(diag.global_p_value)


if __name__ == "__main__":
    unittest.main(verbosity=2)
