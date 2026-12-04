"""Configuration for the NyayaTriage fixed Top-K prioritization layer.

All weights and urgency criteria are ILLUSTRATIVE DEMONSTRATION PARAMETERS ONLY
and do not represent approved operational or judicial policy.
"""

from __future__ import annotations

from dataclasses import dataclass, field


ILLUSTRATIVE_POLICY_DISCLAIMER = (
    "ILLUSTRATIVE DEMONSTRATION ONLY: Weights and urgency criteria are not approved "
    "operational policy. This shortlist is not a judicial recommendation; human review "
    "is required as the final step."
)


@dataclass(frozen=True)
class PolicyWeights:
    """Illustrative demonstration policy weights (not approved operational policy)."""

    prolonged_delay_risk: float = 0.35
    urgency_flag: float = 0.30
    adjournment_burden: float = 0.20
    case_age: float = 0.15

    def __post_init__(self) -> None:
        values = (
            self.prolonged_delay_risk,
            self.urgency_flag,
            self.adjournment_burden,
            self.case_age,
        )
        if any(v < 0 for v in values):
            raise ValueError("All policy weights must be non-negative.")
        if sum(values) <= 0:
            raise ValueError("Sum of policy weights must be strictly positive.")

    def normalized(self) -> PolicyWeights:
        """Return weights scaled to sum to 1.0."""
        total = (
            self.prolonged_delay_risk
            + self.urgency_flag
            + self.adjournment_burden
            + self.case_age
        )
        return PolicyWeights(
            prolonged_delay_risk=self.prolonged_delay_risk / total,
            urgency_flag=self.urgency_flag / total,
            adjournment_burden=self.adjournment_burden / total,
            case_age=self.case_age / total,
        )


@dataclass(frozen=True)
class EligibilityConfig:
    """Documented eligibility rules for pending case prioritization."""

    id_column: str = "ddl_case_id"
    event_column: str = "event"
    duration_column: str = "duration_days"
    min_pendency_days: int = 1


@dataclass(frozen=True)
class PrioritizationConfig:
    """Top-level configuration for fixed Top-K prioritization."""

    top_k: int = 10
    weights: PolicyWeights = field(default_factory=PolicyWeights)
    eligibility: EligibilityConfig = field(default_factory=EligibilityConfig)
    model_delay_column: str = "cond_surv_prob_365d"
    urgency_column: str = "synthetic_urgency_flag"
    adjournment_column: str = "synthetic_adjournment_count"
    policy_notice: str = ILLUSTRATIVE_POLICY_DISCLAIMER

    def __post_init__(self) -> None:
        if self.top_k <= 0:
            raise ValueError("top_k must be a positive integer.")
