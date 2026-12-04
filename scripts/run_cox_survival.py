"""End-to-end runner for the NyayaTriage Cox Proportional Hazards survival pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from nyayatriage.survival import (
    CoxPHConfig,
    CoxPHModel,
    DatasetSchemaConfig,
    SplitConfig,
    SurvivalPipelineConfig,
    SurvivalPreprocessor,
    build_default_model_status_cards,
    evaluate_survival_model,
    generate_html_report,
    load_survival_dataset,
    mark_cox_ph_trained,
    render_survival_curves_svg,
    save_training_artifacts,
    select_representative_cases,
    split_survival_dataset,
)

DEFAULT_DATA_PATH = REPO_ROOT / "data" / "synthetic" / "nyayatriage_synthetic_cases.csv"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "survival"


def run_pipeline(config: SurvivalPipelineConfig) -> dict[str, Path]:
    """Execute the full Cox PH survival training, evaluation, and reporting pipeline."""
    df = load_survival_dataset(config.data_path, config.schema)
    split = split_survival_dataset(df, config.schema, config.split)

    preprocessor = SurvivalPreprocessor(
        numerical_features=split.active_numerical_features,
        categorical_features=split.active_categorical_features,
        schema=config.schema,
    )
    X_train_mat = preprocessor.fit_transform(split.X_train)
    X_test_mat = preprocessor.transform(split.X_test)

    model = CoxPHModel(config=config.cox_ph)
    model.fit(
        X_train_mat,
        split.y_time_train,
        split.y_event_train,
        feature_names=preprocessor.feature_names_out_,
    )
    assert model.fit_result_ is not None

    test_risk_scores = model.predict_risk_score(X_test_mat)
    eval_grid = np.linspace(
        float(np.percentile(split.y_time_test, 5)),
        float(np.percentile(split.y_time_test, 95)),
        60,
    )
    _, test_surv_matrix = model.predict_survival_function(X_test_mat, times=eval_grid)

    eval_report = evaluate_survival_model(
        train_times=split.y_time_train,
        train_events=split.y_event_train,
        test_times=split.y_time_test,
        test_events=split.y_event_test,
        risk_scores=test_risk_scores,
        surv_preds=test_surv_matrix,
        times_grid=eval_grid,
    )

    cards = build_default_model_status_cards()
    cards = mark_cox_ph_trained(
        cards=cards,
        eval_report=eval_report,
        n_features_transformed=len(preprocessor.feature_names_out_),
        converged=model.fit_result_.converged,
        n_iter=model.fit_result_.n_iter,
    )

    config_path, cards_path = save_training_artifacts(
        output_dir=config.output_dir,
        config=config,
        split=split,
        feature_names_out=preprocessor.feature_names_out_,
        cards=cards,
    )

    # Select representative cases and generate individual predictions + survival curves
    selected_df = select_representative_cases(
        split.test_df,
        test_risk_scores,
        schema=config.schema,
        n_cases=4,
    )
    predictor_cols = list(split.active_numerical_features + split.active_categorical_features)
    X_sel_mat = preprocessor.transform(selected_df[predictor_cols])

    case_summaries = model.predict_case_summaries(
        X_sel_mat,
        case_ids=selected_df[config.schema.id_column],
        horizons_days=config.prediction_horizons_days,
    )
    preds_path = config.output_dir / "selected_case_predictions.csv"
    case_summaries.to_csv(preds_path, index=False)

    curve_times, curve_surv = model.predict_survival_function(X_sel_mat)
    case_labels = [
        f"{row[config.schema.id_column]} ({row['type_name']})"
        if "type_name" in selected_df.columns
        else str(row[config.schema.id_column])
        for _, row in selected_df.iterrows()
    ]
    svg_chart = render_survival_curves_svg(
        times_grid=curve_times,
        surv_matrix=curve_surv,
        case_labels=case_labels,
        max_days=min(float(np.max(curve_times)), 2500.0),
    )

    report_path = generate_html_report(
        output_path=config.output_dir / "survival_report.html",
        cards=cards,
        svg_chart=svg_chart,
        case_summaries=case_summaries,
        selected_cases_df=selected_df,
        schema=config.schema,
        top_coefs=model.get_top_coefficients(top_n=10),
    )

    # Console summary
    print("=" * 72)
    print(f"NyayaTriage Survival Pipeline ({'SYNTHETIC' if config.schema.is_synthetic else config.schema.dataset_name})")
    print(f"Train: {len(split.train_df):,} (event={split.y_event_train.mean():.2%}) | Test: {len(split.test_df):,} (event={split.y_event_test.mean():.2%})")
    print(f"Transformed features: {len(preprocessor.feature_names_out_)} | Converged: {model.fit_result_.converged} ({model.fit_result_.n_iter} iters)")
    print("-" * 72)
    print("Model-Status Cards:")
    for card in cards:
        if card.status == "trained" and card.metrics:
            c_idx = card.metrics["c_index"]
            ibs = card.metrics["integrated_brier_score"]
            print(f"  [TRAINED]         {card.model_name:<24} C-index={c_idx:.4f}, IBS={ibs:.4f}")
        else:
            print(f"  [NOT IMPLEMENTED] {card.model_name:<24} metrics=None ({card.notes})")
    print("-" * 72)
    print("Selected Case Predictions:")
    print(case_summaries.to_string(index=False))
    print("-" * 72)
    print(f"Saved: {config_path}")
    print(f"Saved: {cards_path}")
    print(f"Saved: {preds_path}")
    print(f"Saved: {report_path}")
    print("=" * 72)

    return {
        "training_config": config_path,
        "model_status_cards": cards_path,
        "selected_case_predictions": preds_path,
        "html_report": report_path,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run NyayaTriage Cox PH survival analysis.")
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--l2-penalizer", type=float, default=0.01)
    args = parser.parse_args()

    config = SurvivalPipelineConfig(
        data_path=args.data_path,
        output_dir=args.output_dir,
        schema=DatasetSchemaConfig(),
        split=SplitConfig(test_size=args.test_size, random_state=args.random_state),
        cox_ph=CoxPHConfig(l2_penalizer=args.l2_penalizer),
    )
    run_pipeline(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
