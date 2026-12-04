"""End-to-end runner for the NyayaTriage fixed Top-K prioritization module."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from nyayatriage.prioritization import (
    ILLUSTRATIVE_POLICY_DISCLAIMER,
    PolicyWeights,
    PrioritizationConfig,
    compute_priority_scores,
    export_shortlist_csv,
    filter_eligible_pending_cases,
    format_score_breakdown,
    rank_and_select_top_k,
)
from nyayatriage.survival import (
    CoxPHConfig,
    CoxPHModel,
    DatasetSchemaConfig,
    SplitConfig,
    SurvivalPreprocessor,
    load_survival_dataset,
    split_survival_dataset,
)

DEFAULT_DATA_PATH = REPO_ROOT / "data" / "synthetic" / "nyayatriage_synthetic_cases.csv"
DEFAULT_OUTPUT_CSV = REPO_ROOT / "outputs" / "prioritization" / "top_k_shortlist.csv"


def run_prioritization(
    data_path: Path,
    output_csv: Path,
    config: PrioritizationConfig,
) -> Path:
    """Generate survival-informed Top-K shortlist for eligible pending cases."""
    schema = DatasetSchemaConfig()
    df = load_survival_dataset(data_path, schema)

    # Survival modelling layer: fit Cox PH on training split and score eligible pending cases
    split = split_survival_dataset(df, schema, SplitConfig())
    preprocessor = SurvivalPreprocessor(
        split.active_numerical_features,
        split.active_categorical_features,
        schema=schema,
    )
    X_train = preprocessor.fit_transform(split.X_train)
    cox = CoxPHModel(CoxPHConfig())
    cox.fit(X_train, split.y_time_train, split.y_event_train, feature_names=preprocessor.feature_names_out_)

    # Prioritization layer: filter eligible pending cases first
    eligible_df = filter_eligible_pending_cases(df, config.eligibility)
    predictor_cols = list(split.active_numerical_features + split.active_categorical_features)
    X_eligible = preprocessor.transform(eligible_df[predictor_cols])
    eligible_df[config.model_delay_column] = cox.predict_conditional_survival(
        X_eligible,
        elapsed_days=eligible_df[config.eligibility.duration_column].to_numpy(dtype=float),
        horizon_days=365.0,
    )

    scored_df = compute_priority_scores(eligible_df, config)
    shortlist_df = rank_and_select_top_k(scored_df, top_k=config.top_k, config=config)
    saved_path = export_shortlist_csv(shortlist_df, output_csv)

    print("=" * 88)
    print("NyayaTriage Fixed Top-K Prioritization")
    print(f"Notice: {ILLUSTRATIVE_POLICY_DISCLAIMER}")
    print(f"Eligible pending cases: {len(eligible_df):,} | Selected Top-K: {len(shortlist_df)}")
    print("-" * 88)
    print(format_score_breakdown(shortlist_df))
    print("-" * 88)
    print(f"Exported CSV: {saved_path}")
    print("=" * 88)
    return saved_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Run NyayaTriage fixed Top-K prioritization.")
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--w-delay", type=float, default=0.35)
    parser.add_argument("--w-urgency", type=float, default=0.30)
    parser.add_argument("--w-adjournments", type=float, default=0.20)
    parser.add_argument("--w-age", type=float, default=0.15)
    args = parser.parse_args()

    weights = PolicyWeights(
        prolonged_delay_risk=args.w_delay,
        urgency_flag=args.w_urgency,
        adjournment_burden=args.w_adjournments,
        case_age=args.w_age,
    )
    cfg = PrioritizationConfig(top_k=args.top_k, weights=weights)
    run_prioritization(args.data_path, args.output_csv, cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
