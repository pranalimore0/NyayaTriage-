"""Modular survival analysis package for NyayaTriage."""

from nyayatriage.survival.config import (
    CoxPHConfig,
    DatasetSchemaConfig,
    SplitConfig,
    SurvivalPipelineConfig,
)
from nyayatriage.survival.cox_ph import CoxFitResult, CoxPHModel
from nyayatriage.survival.data_loader import (
    SurvivalSplit,
    load_survival_dataset,
    resolve_predictor_columns,
    split_survival_dataset,
)
from nyayatriage.survival.evaluation import (
    EvaluationReport,
    compute_harrell_c_index,
    compute_integrated_brier_score,
    compute_kaplan_meier,
    evaluate_survival_model,
)
from nyayatriage.survival.ph_diagnostics import (
    FeaturePHDiagnostic,
    GlobalPHDiagnostic,
    compute_schoenfeld_residuals,
    diagnose_proportional_hazards,
    feature_diagnostics_to_frame,
)
from nyayatriage.survival.preprocessing import SurvivalPreprocessor
from nyayatriage.survival.registry import (
    ModelStatusCard,
    build_default_model_status_cards,
    mark_cox_ph_trained,
    save_training_artifacts,
)
from nyayatriage.survival.reporting import (
    generate_html_report,
    render_survival_curves_svg,
    select_representative_cases,
)

__all__ = [
    "CoxFitResult",
    "CoxPHConfig",
    "CoxPHModel",
    "DatasetSchemaConfig",
    "EvaluationReport",
    "FeaturePHDiagnostic",
    "GlobalPHDiagnostic",
    "ModelStatusCard",
    "SplitConfig",
    "SurvivalPipelineConfig",
    "SurvivalPreprocessor",
    "SurvivalSplit",
    "build_default_model_status_cards",
    "compute_harrell_c_index",
    "compute_integrated_brier_score",
    "compute_kaplan_meier",
    "compute_schoenfeld_residuals",
    "diagnose_proportional_hazards",
    "evaluate_survival_model",
    "feature_diagnostics_to_frame",
    "generate_html_report",
    "load_survival_dataset",
    "mark_cox_ph_trained",
    "render_survival_curves_svg",
    "resolve_predictor_columns",
    "save_training_artifacts",
    "select_representative_cases",
    "split_survival_dataset",
]
