"""Feature preprocessing for survival models with strict leakage prevention."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from nyayatriage.survival.config import DatasetSchemaConfig


class SurvivalPreprocessor:
    """Preprocess numerical and categorical survival predictors without leakage."""

    def __init__(
        self,
        numerical_features: tuple[str, ...],
        categorical_features: tuple[str, ...],
        schema: DatasetSchemaConfig | None = None,
    ) -> None:
        self.numerical_features = tuple(numerical_features)
        self.categorical_features = tuple(categorical_features)
        self.schema = schema or DatasetSchemaConfig()
        self._transformer: ColumnTransformer | None = None
        self.feature_names_out_: list[str] = []

        self.assert_no_leakage()

    def assert_no_leakage(self) -> None:
        """Verify that no identifier or target-leaking columns are in predictors."""
        predictors = set(self.numerical_features) | set(self.categorical_features)
        leaked = predictors & self.schema.all_excluded_columns
        if leaked:
            raise ValueError(
                f"Forbidden identifier or target-leaking columns in predictors: {sorted(leaked)}"
            )

    def _prepare_frame(self, X: pd.DataFrame) -> pd.DataFrame:
        frame = X[list(self.numerical_features + self.categorical_features)].copy()
        for col in self.categorical_features:
            frame[col] = frame[col].astype("object").where(frame[col].notna(), np.nan)
            non_null = frame[col].notna()
            frame.loc[non_null, col] = frame.loc[non_null, col].astype(str)
        return frame

    def _build_transformer(self) -> ColumnTransformer:
        transformers: list[tuple[str, Pipeline, list[str]]] = []

        if self.numerical_features:
            num_pipe = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]
            )
            transformers.append(("num", num_pipe, list(self.numerical_features)))

        if self.categorical_features:
            cat_pipe = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    (
                        "encoder",
                        OneHotEncoder(
                            drop="first",
                            handle_unknown="ignore",
                            sparse_output=False,
                        ),
                    ),
                ]
            )
            transformers.append(("cat", cat_pipe, list(self.categorical_features)))

        return ColumnTransformer(transformers=transformers, remainder="drop")

    def fit_transform(self, X: pd.DataFrame) -> np.ndarray:
        """Fit preprocessing on training predictors and return transformed matrix."""
        self.assert_no_leakage()
        prepared = self._prepare_frame(X)
        self._transformer = self._build_transformer()
        matrix = self._transformer.fit_transform(prepared)
        self.feature_names_out_ = list(self._transformer.get_feature_names_out())
        return np.asarray(matrix, dtype=float)

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """Transform predictors using the fitted preprocessor."""
        if self._transformer is None:
            raise RuntimeError("SurvivalPreprocessor must be fitted before calling transform().")
        prepared = self._prepare_frame(X)
        matrix = self._transformer.transform(prepared)
        return np.asarray(matrix, dtype=float)
