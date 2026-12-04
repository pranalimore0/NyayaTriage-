"""Model-status cards and training configuration persistence."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from nyayatriage.survival.config import SurvivalPipelineConfig
from nyayatriage.survival.data_loader import SurvivalSplit
from nyayatriage.survival.evaluation import EvaluationReport

ModelStatus = Literal["trained", "not_implemented", "failed"]


@dataclass
class ModelStatusCard:
    """Status card for a survival model in the NyayaTriage suite."""

    model_name: str
    family: str
    status: ModelStatus
    implemented: bool
    executed: bool
    metrics: dict[str, Any] | None
    training_summary: dict[str, Any] | None
    notes: str
    updated_at_utc: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_default_model_status_cards() -> list[ModelStatusCard]:
    """Initialize status cards for all four target survival models.

    Unimplemented models have `metrics=None` and are never assigned fabricated values.
    """
    now = datetime.now(timezone.utc).isoformat()
    return [
        ModelStatusCard(
            model_name="Cox PH",
            family="Semi-parametric Proportional Hazards (Breslow)",
            status="not_implemented",
            implemented=True,
            executed=False,
            metrics=None,
            training_summary=None,
            notes="Implemented; awaiting pipeline execution.",
            updated_at_utc=now,
        ),
        ModelStatusCard(
            model_name="Random Survival Forest",
            family="Non-parametric Ensemble Survival Trees",
            status="not_implemented",
            implemented=False,
            executed=False,
            metrics=None,
            training_summary=None,
            notes="Not yet implemented. No performance metrics recorded or fabricated.",
            updated_at_utc=now,
        ),
        ModelStatusCard(
            model_name="DeepSurv",
            family="Neural Cox Proportional Hazards",
            status="not_implemented",
            implemented=False,
            executed=False,
            metrics=None,
            training_summary=None,
            notes="Not yet implemented. No performance metrics recorded or fabricated.",
            updated_at_utc=now,
        ),
        ModelStatusCard(
            model_name="DeepHit",
            family="Discrete-Time Deep Survival Network",
            status="not_implemented",
            implemented=False,
            executed=False,
            metrics=None,
            training_summary=None,
            notes="Not yet implemented. No performance metrics recorded or fabricated.",
            updated_at_utc=now,
        ),
    ]


def mark_cox_ph_trained(
    cards: list[ModelStatusCard],
    eval_report: EvaluationReport,
    n_features_transformed: int,
    converged: bool,
    n_iter: int,
) -> list[ModelStatusCard]:
    """Update the Cox PH card to `trained` only after successful execution."""
    if not converged:
        raise RuntimeError("Refusing to mark Cox PH as trained because optimization did not converge.")

    now = datetime.now(timezone.utc).isoformat()
    updated: list[ModelStatusCard] = []
    for card in cards:
        if card.model_name == "Cox PH":
            updated.append(
                ModelStatusCard(
                    model_name=card.model_name,
                    family=card.family,
                    status="trained",
                    implemented=True,
                    executed=True,
                    metrics=eval_report.to_dict(),
                    training_summary={
                        "n_transformed_features": n_features_transformed,
                        "converged": converged,
                        "n_iter": n_iter,
                    },
                    notes="Trained and evaluated on held-out test split.",
                    updated_at_utc=now,
                )
            )
        else:
            updated.append(card)
    return updated


def save_training_artifacts(
    output_dir: Path,
    config: SurvivalPipelineConfig,
    split: SurvivalSplit,
    feature_names_out: list[str],
    cards: list[ModelStatusCard],
) -> tuple[Path, Path]:
    """Persist training configuration and model-status cards as JSON."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    config_payload = {
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "pipeline_config": config.to_dict(),
        "dataset_summary": {
            "dataset_name": config.schema.dataset_name,
            "is_synthetic": config.schema.is_synthetic,
            "n_train": int(len(split.train_df)),
            "n_test": int(len(split.test_df)),
            "train_event_rate": float(split.y_event_train.mean()),
            "test_event_rate": float(split.y_event_test.mean()),
            "active_numerical_features": list(split.active_numerical_features),
            "active_categorical_features": list(split.active_categorical_features),
            "excluded_identifier_columns": list(config.schema.excluded_identifier_columns),
            "excluded_leakage_columns": list(config.schema.excluded_leakage_columns),
            "n_transformed_features": len(feature_names_out),
            "transformed_feature_names": list(feature_names_out),
        },
    }

    config_path = output_dir / "training_config.json"
    cards_path = output_dir / "model_status_cards.json"

    config_path.write_text(json.dumps(config_payload, indent=2), encoding="utf-8")
    cards_path.write_text(
        json.dumps([card.to_dict() for card in cards], indent=2),
        encoding="utf-8",
    )
    return config_path, cards_path
