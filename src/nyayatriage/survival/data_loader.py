"""Dataset loading and reproducible train/test splitting for survival analysis."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from nyayatriage.survival.config import DatasetSchemaConfig, SplitConfig


@dataclass
class SurvivalSplit:
    """Container for train/test splits with preserved case IDs and targets."""

    train_df: pd.DataFrame
    test_df: pd.DataFrame
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_time_train: np.ndarray
    y_event_train: np.ndarray
    y_time_test: np.ndarray
    y_event_test: np.ndarray
    train_ids: pd.Series
    test_ids: pd.Series
    active_numerical_features: tuple[str, ...]
    active_categorical_features: tuple[str, ...]


def load_survival_dataset(
    csv_path: Path,
    schema: DatasetSchemaConfig,
) -> pd.DataFrame:
    """Load a survival CSV and validate required target and identifier columns."""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Survival dataset not found: {csv_path}")

    df = pd.read_csv(csv_path, keep_default_na=True)

    required_core = [schema.id_column, schema.duration_column, schema.event_column]
    missing_core = [col for col in required_core if col not in df.columns]
    if missing_core:
        raise ValueError(f"Missing required core columns: {missing_core}")

    if (df[schema.duration_column] <= 0).any() or df[schema.duration_column].isna().any():
        raise ValueError(f"Column '{schema.duration_column}' must be strictly positive and non-null.")

    if not df[schema.event_column].isin([0, 1]).all():
        raise ValueError(f"Column '{schema.event_column}' must contain only 0 and 1.")

    return df


def resolve_predictor_columns(
    df: pd.DataFrame,
    schema: DatasetSchemaConfig,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Resolve active numerical and categorical predictor columns, excluding leakage/IDs."""
    excluded = schema.all_excluded_columns

    num_cols = tuple(
        col for col in schema.numerical_features
        if col in df.columns and col not in excluded
    )
    cat_cols = tuple(
        col for col in schema.categorical_features
        if col in df.columns and col not in excluded
    )

    if not num_cols and not cat_cols:
        raise ValueError("No valid predictor columns found after excluding identifiers and leakage.")

    return num_cols, cat_cols


def split_survival_dataset(
    df: pd.DataFrame,
    schema: DatasetSchemaConfig,
    split_config: SplitConfig,
) -> SurvivalSplit:
    """Create a reproducible train/test split and separate predictors from targets/IDs."""
    num_cols, cat_cols = resolve_predictor_columns(df, schema)
    predictor_cols = list(num_cols + cat_cols)

    stratify_target = df[schema.event_column] if split_config.stratify_by_event else None
    train_df, test_df = train_test_split(
        df,
        test_size=split_config.test_size,
        random_state=split_config.random_state,
        stratify=stratify_target,
    )

    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    return SurvivalSplit(
        train_df=train_df,
        test_df=test_df,
        X_train=train_df[predictor_cols].copy(),
        X_test=test_df[predictor_cols].copy(),
        y_time_train=train_df[schema.duration_column].to_numpy(dtype=float),
        y_event_train=train_df[schema.event_column].to_numpy(dtype=int),
        y_time_test=test_df[schema.duration_column].to_numpy(dtype=float),
        y_event_test=test_df[schema.event_column].to_numpy(dtype=int),
        train_ids=train_df[schema.id_column].copy(),
        test_ids=test_df[schema.id_column].copy(),
        active_numerical_features=num_cols,
        active_categorical_features=cat_cols,
    )
