"""Tests for the NyayaTriage fixed Top-K prioritization module."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from nyayatriage.prioritization import (
    EligibilityConfig,
    ILLUSTRATIVE_POLICY_DISCLAIMER,
    PolicyWeights,
    PrioritizationConfig,
    compute_priority_scores,
    export_shortlist_csv,
    filter_eligible_pending_cases,
    min_max_normalize,
    rank_and_select_top_k,
)


def _sample_cases() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ddl_case_id": [
                "SYNTHETIC-1",
                "SYNTHETIC-2",
                "SYNTHETIC-3",
                "SYNTHETIC-4",
                "SYNTHETIC-5",
            ],
            "event": [0, 1, 0, 0, 0],
            "duration_days": [500, 900, 500, 100, 0],
            "surv_prob_365d": [0.80, 0.90, 0.80, 0.20, 0.50],
            "synthetic_urgency_flag": [1, 1, 1, 0, 1],
            "synthetic_adjournment_count": [4, 10, 6, 1, 2],
        }
    )


class TestPrioritization(unittest.TestCase):
    def test_eligibility_filter_pending_only(self) -> None:
        df = _sample_cases()
        eligible = filter_eligible_pending_cases(df, EligibilityConfig(min_pendency_days=1))
        # SYNTHETIC-2 is disposed (event=1); SYNTHETIC-5 has duration_days=0
        self.assertEqual(list(eligible["ddl_case_id"]), ["SYNTHETIC-1", "SYNTHETIC-3", "SYNTHETIC-4"])
        self.assertTrue((eligible["event"] == 0).all())

    def test_scoring_calculation_and_normalization(self) -> None:
        s = pd.Series([10.0, 20.0, 30.0])
        norm = min_max_normalize(s)
        self.assertAlmostEqual(float(norm.iloc[0]), 0.0)
        self.assertAlmostEqual(float(norm.iloc[1]), 0.5)
        self.assertAlmostEqual(float(norm.iloc[2]), 1.0)

        # Constant series normalizes to 0.0
        const_norm = min_max_normalize(pd.Series([5.0, 5.0]))
        self.assertTrue((const_norm == 0.0).all())

        df = _sample_cases()
        eligible = filter_eligible_pending_cases(df)
        cfg = PrioritizationConfig(
            top_k=2,
            weights=PolicyWeights(
                prolonged_delay_risk=0.4,
                urgency_flag=0.3,
                adjournment_burden=0.2,
                case_age=0.1,
            ),
        )
        scored = compute_priority_scores(eligible, cfg)
        self.assertTrue(((scored["priority_score"] >= -1e-12) & (scored["priority_score"] <= 1.0 + 1e-12)).all())
        self.assertTrue((scored["human_review_status"] == "PENDING_HUMAN_REVIEW").all())
        self.assertEqual(scored["policy_notice"].iloc[0], ILLUSTRATIVE_POLICY_DISCLAIMER)

    def test_ranking_and_tie_breaking(self) -> None:
        # Two cases with identical priority_score and duration_days, differing in adjournments
        df = pd.DataFrame(
            {
                "ddl_case_id": ["SYNTHETIC-B", "SYNTHETIC-A", "SYNTHETIC-C"],
                "event": [0, 0, 0],
                "duration_days": [400, 400, 200],
                "surv_prob_365d": [0.7, 0.7, 0.2],
                "synthetic_urgency_flag": [1, 1, 0],
                "synthetic_adjournment_count": [3, 3, 1],
            }
        )
        cfg = PrioritizationConfig(top_k=3)
        scored = compute_priority_scores(df, cfg)
        ranked = rank_and_select_top_k(scored, top_k=3, config=cfg)
        # Tie between SYNTHETIC-A and SYNTHETIC-B broken by ddl_case_id ascending
        self.assertEqual(list(ranked["ddl_case_id"]), ["SYNTHETIC-A", "SYNTHETIC-B", "SYNTHETIC-C"])
        self.assertEqual(list(ranked["priority_rank"]), [1, 2, 3])

    def test_top_k_selection_and_csv_export(self) -> None:
        df = _sample_cases()
        eligible = filter_eligible_pending_cases(df)
        cfg = PrioritizationConfig(top_k=2)
        scored = compute_priority_scores(eligible, cfg)
        shortlist = rank_and_select_top_k(scored, top_k=2, config=cfg)

        self.assertEqual(len(shortlist), 2)
        self.assertEqual(list(shortlist["priority_rank"]), [1, 2])
        # SYNTHETIC-3 has more adjournments than SYNTHETIC-1, so it ranks #1
        self.assertEqual(shortlist["ddl_case_id"].iloc[0], "SYNTHETIC-3")

        with tempfile.TemporaryDirectory() as tmpdir:
            out_csv = Path(tmpdir) / "shortlist.csv"
            export_shortlist_csv(shortlist, out_csv)
            self.assertTrue(out_csv.exists())
            loaded = pd.read_csv(out_csv)
            self.assertEqual(len(loaded), 2)

    def test_min_max_normalize_missing_and_infinite_values(self) -> None:
        import numpy as np

        # NaN with valid values in [0.5, 0.9]: 0.5 -> 0.0, 0.7 -> 0.5, 0.9 -> 1.0, NaN -> 0.0
        s_nan = pd.Series([0.5, np.nan, 0.7, 0.9])
        norm_nan = min_max_normalize(s_nan)
        self.assertAlmostEqual(float(norm_nan.iloc[0]), 0.0)
        self.assertAlmostEqual(float(norm_nan.iloc[1]), 0.0)
        self.assertAlmostEqual(float(norm_nan.iloc[2]), 0.5)
        self.assertAlmostEqual(float(norm_nan.iloc[3]), 1.0)
        self.assertTrue(np.all(np.isfinite(norm_nan)))

        # All-missing values -> all 0.0
        s_all_nan = pd.Series([np.nan, None, np.nan])
        norm_all_nan = min_max_normalize(s_all_nan)
        self.assertTrue((norm_all_nan == 0.0).all())

        # Constant-valued column -> all 0.0
        s_const = pd.Series([42.0, 42.0, 42.0])
        norm_const = min_max_normalize(s_const)
        self.assertTrue((norm_const == 0.0).all())

        # Infinite values excluded from bounds and imputed to 0.0
        s_inf = pd.Series([0.5, np.inf, -np.inf, 0.9])
        norm_inf = min_max_normalize(s_inf)
        self.assertAlmostEqual(float(norm_inf.iloc[0]), 0.0)
        self.assertAlmostEqual(float(norm_inf.iloc[1]), 0.0)
        self.assertAlmostEqual(float(norm_inf.iloc[2]), 0.0)
        self.assertAlmostEqual(float(norm_inf.iloc[3]), 1.0)
        self.assertTrue(np.all(np.isfinite(norm_inf)))

    def test_priority_score_no_nan_or_inf_with_dirty_inputs(self) -> None:
        import numpy as np

        df = pd.DataFrame(
            {
                "ddl_case_id": ["SYNTHETIC-1", "SYNTHETIC-2", "SYNTHETIC-3"],
                "event": [0, 0, 0],
                "duration_days": [100, 200, 300],
                "surv_prob_365d": [0.5, np.nan, 0.9],
                "synthetic_urgency_flag": [1, np.inf, 0],
                "synthetic_adjournment_count": [np.nan, np.nan, np.nan],
            }
        )
        scored = compute_priority_scores(df, PrioritizationConfig(top_k=3))
        self.assertTrue(np.all(np.isfinite(scored["priority_score"])))
        self.assertTrue(((scored["priority_score"] >= 0.0) & (scored["priority_score"] <= 1.0)).all())
        contrib_sum = (
            scored["contrib_delay_risk"]
            + scored["contrib_urgency"]
            + scored["contrib_adjournments"]
            + scored["contrib_case_age"]
        )
        np.testing.assert_allclose(scored["priority_score"], contrib_sum, atol=1e-12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
