"""Shared session state and cached module orchestration for NyayaTriage Streamlit UI.

All survival modelling and prioritization logic lives in `nyayatriage.survival`
and `nyayatriage.prioritization`. This module only coordinates their execution.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for p in (str(SRC_DIR), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from nyayatriage.survival import (
    CoxPHConfig,
    CoxPHModel,
    DatasetSchemaConfig,
    EvaluationReport,
    ModelStatusCard,
    SplitConfig,
    SurvivalPreprocessor,
    SurvivalSplit,
    build_default_model_status_cards,
    evaluate_survival_model,
    load_survival_dataset,
    mark_cox_ph_trained,
    split_survival_dataset,
)

DEFAULT_SYNTHETIC_CSV = REPO_ROOT / "data" / "synthetic" / "nyayatriage_synthetic_cases.csv"


@dataclass
class SurvivalBundle:
    """Outputs of the survival modelling layer for the active dataset."""

    schema: DatasetSchemaConfig
    split: SurvivalSplit
    preprocessor: SurvivalPreprocessor
    model: CoxPHModel
    eval_report: EvaluationReport
    cards: list[ModelStatusCard]
    test_risk_scores: np.ndarray


def _fit_survival_bundle(df: pd.DataFrame, schema: DatasetSchemaConfig) -> SurvivalBundle:
    split = split_survival_dataset(df, schema, SplitConfig())
    preprocessor = SurvivalPreprocessor(
        numerical_features=split.active_numerical_features,
        categorical_features=split.active_categorical_features,
        schema=schema,
    )
    X_train_mat = preprocessor.fit_transform(split.X_train)
    X_test_mat = preprocessor.transform(split.X_test)

    model = CoxPHModel(CoxPHConfig())
    model.fit(
        X_train_mat,
        split.y_time_train,
        split.y_event_train,
        feature_names=preprocessor.feature_names_out_,
    )
    assert model.fit_result_ is not None

    test_risk = model.predict_risk_score(X_test_mat)
    eval_grid = np.linspace(
        float(np.percentile(split.y_time_test, 5)),
        float(np.percentile(split.y_time_test, 95)),
        60,
    )
    _, test_surv = model.predict_survival_function(X_test_mat, times=eval_grid)

    eval_report = evaluate_survival_model(
        train_times=split.y_time_train,
        train_events=split.y_event_train,
        test_times=split.y_time_test,
        test_events=split.y_event_test,
        risk_scores=test_risk,
        surv_preds=test_surv,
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

    return SurvivalBundle(
        schema=schema,
        split=split,
        preprocessor=preprocessor,
        model=model,
        eval_report=eval_report,
        cards=cards,
        test_risk_scores=test_risk,
    )


def init_session_state() -> None:
    """Initialize active dataset and survival bundle in Streamlit session_state."""
    if "active_df" not in st.session_state:
        schema = DatasetSchemaConfig()
        df = load_survival_dataset(DEFAULT_SYNTHETIC_CSV, schema)
        st.session_state["active_df"] = df
        st.session_state["active_schema"] = schema
        st.session_state["is_synthetic"] = True
        st.session_state["dataset_name"] = "nyayatriage_synthetic_cases.csv"
        st.session_state["survival_bundle"] = _fit_survival_bundle(df, schema)


def set_active_dataset(
    df: pd.DataFrame,
    dataset_name: str,
    is_synthetic: bool,
) -> SurvivalBundle:
    """Replace the active dataset and recompute the survival bundle."""
    schema = DatasetSchemaConfig(dataset_name=dataset_name, is_synthetic=is_synthetic)
    bundle = _fit_survival_bundle(df, schema)
    st.session_state["active_df"] = df
    st.session_state["active_schema"] = schema
    st.session_state["is_synthetic"] = is_synthetic
    st.session_state["dataset_name"] = dataset_name
    st.session_state["survival_bundle"] = bundle
    return bundle


def get_active_state() -> tuple[pd.DataFrame, DatasetSchemaConfig, bool, str, SurvivalBundle]:
    """Return (df, schema, is_synthetic, dataset_name, survival_bundle)."""
    init_session_state()
    return (
        st.session_state["active_df"],
        st.session_state["active_schema"],
        st.session_state["is_synthetic"],
        st.session_state["dataset_name"],
        st.session_state["survival_bundle"],
    )
