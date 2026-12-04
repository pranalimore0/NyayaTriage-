"""Tests for the NyayaTriage Cox PH survival analysis pipeline."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for p in (str(SRC_DIR), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from nyayatriage.data.synthetic_generator import generate_synthetic_judicial_dataset
from nyayatriage.survival import (
    CoxPHConfig,
    CoxPHModel,
    DatasetSchemaConfig,
    SplitConfig,
    SurvivalPipelineConfig,
    SurvivalPreprocessor,
    build_default_model_status_cards,
    compute_harrell_c_index,
    evaluate_survival_model,
    load_survival_dataset,
    resolve_predictor_columns,
    split_survival_dataset,
)
from run_cox_survival import run_pipeline

SYNTHETIC_CSV = REPO_ROOT / "data" / "synthetic" / "nyayatriage_synthetic_cases.csv"


class TestCoxSurvivalPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.schema = DatasetSchemaConfig()
        cls.df = load_survival_dataset(SYNTHETIC_CSV, cls.schema)

    def test_leakage_and_identifiers_excluded(self) -> None:
        num_cols, cat_cols = resolve_predictor_columns(self.df, self.schema)
        all_predictors = set(num_cols) | set(cat_cols)
        self.assertTrue(all_predictors.isdisjoint(self.schema.all_excluded_columns))

        for forbidden in ("ddl_case_id", "disp_name", "date_of_decision", "duration_days", "event"):
            with self.assertRaises(ValueError):
                SurvivalPreprocessor(
                    numerical_features=(forbidden,),
                    categorical_features=(),
                    schema=self.schema,
                )

    def test_reproducible_train_test_split(self) -> None:
        split_cfg = SplitConfig(test_size=0.2, random_state=42, stratify_by_event=True)
        s1 = split_survival_dataset(self.df, self.schema, split_cfg)
        s2 = split_survival_dataset(self.df, self.schema, split_cfg)

        self.assertTrue(s1.train_ids.equals(s2.train_ids))
        self.assertTrue(s1.test_ids.equals(s2.test_ids))
        self.assertAlmostEqual(float(s1.y_event_train.mean()), float(s1.y_event_test.mean()), places=3)

    def test_cox_ph_fit_predict_and_metrics(self) -> None:
        split = split_survival_dataset(self.df, self.schema, SplitConfig())
        prep = SurvivalPreprocessor(
            split.active_numerical_features,
            split.active_categorical_features,
            schema=self.schema,
        )
        X_train = prep.fit_transform(split.X_train)
        X_test = prep.transform(split.X_test)

        model = CoxPHModel(CoxPHConfig(l2_penalizer=0.01))
        model.fit(X_train, split.y_time_train, split.y_event_train, feature_names=prep.feature_names_out_)

        self.assertIsNotNone(model.fit_result_)
        assert model.fit_result_ is not None
        self.assertTrue(model.fit_result_.converged)

        risk = model.predict_risk_score(X_test)
        grid = np.linspace(30.0, 2000.0, 40)
        _, surv = model.predict_survival_function(X_test, times=grid)

        self.assertEqual(surv.shape, (len(X_test), len(grid)))
        self.assertTrue(np.all((surv >= 0.0) & (surv <= 1.0)))
        # Survival curves must be monotonically non-increasing
        self.assertTrue(np.all(np.diff(surv, axis=1) <= 1e-12))

        report = evaluate_survival_model(
            train_times=split.y_time_train,
            train_events=split.y_event_train,
            test_times=split.y_time_test,
            test_events=split.y_event_test,
            risk_scores=risk,
            surv_preds=surv,
            times_grid=grid,
        )
        self.assertIsNotNone(report.c_index)
        assert report.c_index is not None
        self.assertGreater(report.c_index, 0.60)
        self.assertIsNotNone(report.integrated_brier_score)
        assert report.integrated_brier_score is not None
        self.assertGreaterEqual(report.integrated_brier_score, 0.0)
        self.assertLess(report.integrated_brier_score, 0.25)

    def test_evaluation_validity_guards(self) -> None:
        c_idx, pairs, note = compute_harrell_c_index(
            np.array([10.0, 20.0]),
            np.array([1, 1]),
            np.array([np.nan, 0.5]),
        )
        self.assertIsNone(c_idx)
        self.assertEqual(pairs, 0)
        self.assertIsNotNone(note)

    def test_model_status_cards_no_fabricated_metrics(self) -> None:
        cards = build_default_model_status_cards()
        names = [c.model_name for c in cards]
        self.assertEqual(names, ["Cox PH", "Random Survival Forest", "DeepSurv", "DeepHit"])
        for card in cards:
            self.assertEqual(card.status, "not_implemented")
            self.assertIsNone(card.metrics)

    def test_end_to_end_pipeline_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            cfg = SurvivalPipelineConfig(
                data_path=SYNTHETIC_CSV,
                output_dir=out_dir,
                schema=self.schema,
            )
            artifacts = run_pipeline(cfg)
            for path in artifacts.values():
                self.assertTrue(path.exists(), f"Expected artifact missing: {path}")

            cards_data = json.loads(artifacts["model_status_cards"].read_text(encoding="utf-8"))
            by_name = {c["model_name"]: c for c in cards_data}
            self.assertEqual(by_name["Cox PH"]["status"], "trained")
            self.assertIsNotNone(by_name["Cox PH"]["metrics"]["c_index"])
            for unimpl in ("Random Survival Forest", "DeepSurv", "DeepHit"):
                self.assertEqual(by_name[unimpl]["status"], "not_implemented")
                self.assertIsNone(by_name[unimpl]["metrics"])

            html_text = artifacts["html_report"].read_text(encoding="utf-8")
            self.assertIn("<svg", html_text)
            self.assertIn("Cox PH", html_text)
            self.assertIn("Random Survival Forest", html_text)
            self.assertIn("DeepSurv", html_text)
            self.assertIn("DeepHit", html_text)

    def test_ddl_schema_modularity(self) -> None:
        # Simulate a DDL-like dataframe without synthetic_* columns
        df_ddl = generate_synthetic_judicial_dataset(n_records=200, seed=7).drop(
            columns=["synthetic_urgency_flag", "synthetic_adjournment_count"]
        )
        ddl_schema = DatasetSchemaConfig(dataset_name="ddl_judicial_sample", is_synthetic=False)
        split = split_survival_dataset(df_ddl, ddl_schema, SplitConfig())
        self.assertNotIn("synthetic_urgency_flag", split.active_numerical_features)
        self.assertIn("year", split.active_numerical_features)
        self.assertIn("type_name", split.active_categorical_features)

    def test_conditional_survival_math_and_small_denominators(self) -> None:
        split = split_survival_dataset(self.df, self.schema, SplitConfig())
        prep = SurvivalPreprocessor(
            split.active_numerical_features,
            split.active_categorical_features,
            schema=self.schema,
        )
        X_train = prep.fit_transform(split.X_train)
        X_test = prep.transform(split.X_test[:5])

        model = CoxPHModel(CoxPHConfig(l2_penalizer=0.01))
        model.fit(X_train, split.y_time_train, split.y_event_train, feature_names=prep.feature_names_out_)

        elapsed = np.array([100.0, 365.0, 730.0, 1000.0, 50000.0])
        cond = model.predict_conditional_survival(X_test, elapsed_days=elapsed, horizon_days=365.0)
        self.assertEqual(cond.shape, (5,))
        self.assertTrue(np.all(np.isfinite(cond)))
        self.assertTrue(np.all((cond >= 0.0) & (cond <= 1.0)))

        # Verify exact ratio S(a + 365) / S(a) for standard elapsed times
        _, s_a = model.predict_survival_function(X_test[:4], times=elapsed[:4])
        _, s_ah = model.predict_survival_function(X_test[:4], times=elapsed[:4] + 365.0)
        for i in range(4):
            expected = float(s_ah[i, i] / s_a[i, i]) if s_a[i, i] > 1e-12 else 0.0
            self.assertAlmostEqual(float(cond[i]), expected, places=6)

        # When denominator S(a | X) <= min_denom, must safely return 0.0
        cond_guarded = model.predict_conditional_survival(
            X_test[4:5], elapsed_days=np.array([50000.0]), horizon_days=365.0, min_denom=0.99
        )
        self.assertAlmostEqual(float(cond_guarded[0]), 0.0, places=6)

    def test_invalid_csv_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            bad_csv = Path(tmpdir) / "bad.csv"
            pd.DataFrame({"ddl_case_id": ["A"], "duration_days": [-5], "event": [1]}).to_csv(bad_csv, index=False)
            with self.assertRaises(ValueError):
                load_survival_dataset(bad_csv, self.schema)


if __name__ == "__main__":
    unittest.main(verbosity=2)
