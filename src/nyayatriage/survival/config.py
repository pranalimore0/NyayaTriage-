"""Configuration dataclasses for the NyayaTriage survival analysis pipeline.

Designed to be modular so that Development Data Lab (DDL) judicial data can
replace the synthetic dataset by supplying a different `DatasetSchemaConfig`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DatasetSchemaConfig:
    """Column roles and source metadata for a judicial survival dataset."""

    dataset_name: str = "nyayatriage_synthetic_cases"
    is_synthetic: bool = True
    id_column: str = "ddl_case_id"
    duration_column: str = "duration_days"
    event_column: str = "event"
    numerical_features: tuple[str, ...] = (
        "year",
        "female_defendant",
        "female_petitioner",
        "synthetic_urgency_flag",
        "synthetic_adjournment_count",
    )
    categorical_features: tuple[str, ...] = (
        "state_code",
        "judge_position",
        "type_name",
        "purpose_name",
    )
    excluded_identifier_columns: tuple[str, ...] = (
        "ddl_case_id",
        "dist_code",
        "court_no",
    )
    excluded_leakage_columns: tuple[str, ...] = (
        "disp_name",
        "date_of_filing",
        "date_of_decision",
        "date_first_list",
        "date_last_list",
        "date_next_list",
        "duration_days",
        "event",
    )

    @property
    def all_excluded_columns(self) -> set[str]:
        return set(self.excluded_identifier_columns) | set(self.excluded_leakage_columns)


@dataclass(frozen=True)
class SplitConfig:
    """Reproducible train/test split configuration."""

    test_size: float = 0.2
    random_state: int = 42
    stratify_by_event: bool = True


@dataclass(frozen=True)
class CoxPHConfig:
    """Hyperparameters for the Cox Proportional Hazards model."""

    l2_penalizer: float = 0.01
    max_iter: int = 500
    tol: float = 1e-7


@dataclass(frozen=True)
class SurvivalPipelineConfig:
    """Top-level configuration for training, evaluation, and reporting."""

    data_path: Path
    output_dir: Path
    schema: DatasetSchemaConfig = field(default_factory=DatasetSchemaConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    cox_ph: CoxPHConfig = field(default_factory=CoxPHConfig)
    prediction_horizons_days: tuple[int, ...] = (180, 365, 730, 1095)

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        raw["data_path"] = str(self.data_path)
        raw["output_dir"] = str(self.output_dir)
        return raw
