"""SYNTHETIC Judicial Dataset Generator for NyayaTriage.

IMPORTANT NOTICE:
    All records produced by this module are 100% SYNTHETIC and generated solely
    for academic prototyping and software demonstration. While column names are
    inspired by the Development Data Lab (DDL) India Judicial Data schema, the
    distributions, parameters, and outcomes do NOT represent actual Indian
    judicial statistics.

    The common observation cutoff of September 30, 2020 (2020-09-30) is a
    demonstration assumption for right-censoring survival data, NOT a verified
    DDL extraction date.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd

# Reproducibility and demonstration constants
DEFAULT_SEED: Final[int] = 42
DEFAULT_NUM_RECORDS: Final[int] = 10_000
FILING_START_DATE: Final[date] = date(2010, 1, 1)
FILING_END_DATE: Final[date] = date(2018, 12, 31)

# Demonstration assumption for right-censoring (not a verified DDL extraction date)
OBSERVATION_CUTOFF: Final[date] = date(2020, 9, 30)

REQUIRED_COLUMNS: Final[list[str]] = [
    "ddl_case_id",
    "year",
    "state_code",
    "dist_code",
    "court_no",
    "judge_position",
    "female_defendant",
    "female_petitioner",
    "type_name",
    "purpose_name",
    "disp_name",
    "date_of_filing",
    "date_of_decision",
    "date_first_list",
    "date_last_list",
    "date_next_list",
    "duration_days",
    "event",
    "synthetic_urgency_flag",
    "synthetic_adjournment_count",
]

# Synthetic categorical vocabularies (illustrative only, not empirical statistics)
_JUDGE_POSITIONS: Final[list[str]] = [
    "District and Sessions Judge",
    "Additional District Judge",
    "Civil Judge (Senior Division)",
    "Civil Judge (Junior Division)",
    "Chief Judicial Magistrate",
    "Judicial Magistrate First Class",
]

_CASE_TYPES: Final[list[str]] = [
    "Civil Suit",
    "Criminal Trial",
    "Motor Accident Claim",
    "Rent Control",
    "Matrimonial Dispute",
    "Execution Petition",
    "Bail Application",
    "Appeal",
]

_PURPOSE_NAMES: Final[list[str]] = [
    "Admission",
    "Evidence",
    "Arguments",
    "Framing of Charges",
    "Written Statement",
    "Cross Examination",
    "Orders / Judgment",
    "Summons / Notice",
]

_DISPOSAL_NAMES: Final[list[str]] = [
    "Allowed",
    "Dismissed",
    "Decreed",
    "Disposed",
    "Settled / Compromised",
    "Withdrawn",
]

# Illustrative relative scale multipliers per case type for latent survival time
_CASE_TYPE_SCALE_DAYS: Final[dict[str, float]] = {
    "Bail Application": 90.0,
    "Execution Petition": 420.0,
    "Rent Control": 540.0,
    "Motor Accident Claim": 620.0,
    "Matrimonial Dispute": 700.0,
    "Criminal Trial": 820.0,
    "Civil Suit": 900.0,
    "Appeal": 650.0,
}


def generate_synthetic_judicial_dataset(
    n_records: int = DEFAULT_NUM_RECORDS,
    seed: int = DEFAULT_SEED,
    cutoff_date: date = OBSERVATION_CUTOFF,
) -> pd.DataFrame:
    """Generate a SYNTHETIC judicial case dataset with right-censored survival fields.

    Args:
        n_records: Number of synthetic case records to generate.
        seed: Random seed for full reproducibility.
        cutoff_date: Common observation cutoff date for right-censoring
            (default: 2020-09-30, a demonstration assumption).

    Returns:
        DataFrame with `n_records` synthetic records and `REQUIRED_COLUMNS`.
    """
    if n_records <= 0:
        raise ValueError("n_records must be a positive integer.")

    rng = np.random.default_rng(seed)

    # 1. Generate filing dates uniformly between 2010-01-01 and 2018-12-31
    filing_span_days = (FILING_END_DATE - FILING_START_DATE).days
    filing_offsets = rng.integers(0, filing_span_days + 1, size=n_records)
    filing_dates = pd.to_datetime(FILING_START_DATE) + pd.to_timedelta(
        filing_offsets, unit="D"
    )
    years = filing_dates.year.to_numpy(dtype=int)

    # 2. Generate synthetic court, demographic, and case metadata
    state_codes = rng.integers(1, 30, size=n_records)
    dist_codes = rng.integers(1, 45, size=n_records)
    court_nos = rng.integers(1, 25, size=n_records)

    judge_positions = rng.choice(_JUDGE_POSITIONS, size=n_records)
    type_names = rng.choice(_CASE_TYPES, size=n_records)
    purpose_names = rng.choice(_PURPOSE_NAMES, size=n_records)

    # Binary indicators inspired by DDL schema (0 = No, 1 = Yes)
    female_defendant = rng.binomial(1, 0.22, size=n_records)
    female_petitioner = rng.binomial(1, 0.26, size=n_records)

    # Synthetic triage/backlog covariates
    synthetic_urgency_flag = rng.binomial(1, 0.15, size=n_records)
    synthetic_adjournment_count = rng.poisson(lam=3.5, size=n_records)

    # 3. Generate latent disposal times FIRST (strictly positive days)
    base_scales = np.array([_CASE_TYPE_SCALE_DAYS[t] for t in type_names], dtype=float)
    urgency_factor = np.where(synthetic_urgency_flag == 1, 0.65, 1.0)
    adjournment_factor = 1.0 + 0.12 * synthetic_adjournment_count
    effective_scale = base_scales * urgency_factor * adjournment_factor

    # Weibull-like latent duration (shape=1.25) rounded up to >= 1 day
    weibull_draw = rng.weibull(a=1.25, size=n_records)
    latent_disposal_days = np.maximum(1, np.ceil(effective_scale * weibull_draw).astype(int))

    latent_decision_dates = filing_dates + pd.to_timedelta(latent_disposal_days, unit="D")
    cutoff_ts = pd.Timestamp(cutoff_date)

    # 4. Apply right-censoring at the common observation cutoff
    is_disposed = latent_decision_dates <= cutoff_ts
    event = is_disposed.astype(int)

    decision_dates = pd.Series(pd.NaT, index=range(n_records), dtype="datetime64[ns]")
    decision_dates.loc[is_disposed] = latent_decision_dates[is_disposed]

    # Observed end date: decision date for disposed cases, cutoff for pending cases
    observed_end_dates = pd.Series(cutoff_ts, index=range(n_records), dtype="datetime64[ns]")
    observed_end_dates.loc[is_disposed] = latent_decision_dates[is_disposed]

    duration_days = (observed_end_dates - filing_dates).dt.days.to_numpy(dtype=int)

    # 5. Generate logically consistent hearing/listing dates:
    #    date_of_filing <= date_first_list <= date_last_list <= observed_end_date
    first_list_frac = rng.uniform(0.02, 0.25, size=n_records)
    first_list_offsets = np.floor(duration_days * first_list_frac).astype(int)
    first_list_offsets = np.clip(first_list_offsets, 0, duration_days)
    date_first_list = filing_dates + pd.to_timedelta(first_list_offsets, unit="D")

    remaining_after_first = duration_days - first_list_offsets
    last_list_frac = rng.uniform(0.25, 1.0, size=n_records)
    last_list_extra = np.floor(remaining_after_first * last_list_frac).astype(int)
    last_list_offsets = np.clip(first_list_offsets + last_list_extra, first_list_offsets, duration_days)
    date_last_list = filing_dates + pd.to_timedelta(last_list_offsets, unit="D")

    # date_next_list: missing for disposed cases; >= date_last_list (post-cutoff) for pending
    date_next_list = pd.Series(pd.NaT, index=range(n_records), dtype="datetime64[ns]")
    pending_mask = ~is_disposed
    n_pending = int(pending_mask.sum())
    if n_pending > 0:
        next_list_extra_days = rng.integers(7, 120, size=n_pending)
        date_next_list.loc[pending_mask] = cutoff_ts + pd.to_timedelta(
            next_list_extra_days, unit="D"
        )

    # Disposal status name
    disp_choices = rng.choice(_DISPOSAL_NAMES, size=n_records)
    disp_name = np.where(is_disposed, disp_choices, "Pending")

    # Unique synthetic case IDs clearly marked SYNTHETIC
    ddl_case_id = [
        f"SYNTHETIC-DDL-{years[i]}-{i + 1:06d}" for i in range(n_records)
    ]

    df = pd.DataFrame(
        {
            "ddl_case_id": ddl_case_id,
            "year": years,
            "state_code": state_codes,
            "dist_code": dist_codes,
            "court_no": court_nos,
            "judge_position": judge_positions,
            "female_defendant": female_defendant,
            "female_petitioner": female_petitioner,
            "type_name": type_names,
            "purpose_name": purpose_names,
            "disp_name": disp_name,
            "date_of_filing": filing_dates.strftime("%Y-%m-%d"),
            "date_of_decision": decision_dates.dt.strftime("%Y-%m-%d"),
            "date_first_list": date_first_list.strftime("%Y-%m-%d"),
            "date_last_list": date_last_list.strftime("%Y-%m-%d"),
            "date_next_list": date_next_list.dt.strftime("%Y-%m-%d"),
            "duration_days": duration_days,
            "event": event,
            "synthetic_urgency_flag": synthetic_urgency_flag,
            "synthetic_adjournment_count": synthetic_adjournment_count,
        }
    )

    return df[REQUIRED_COLUMNS]


def save_synthetic_dataset(
    output_path: Path,
    n_records: int = DEFAULT_NUM_RECORDS,
    seed: int = DEFAULT_SEED,
    cutoff_date: date = OBSERVATION_CUTOFF,
) -> pd.DataFrame:
    """Generate and save the SYNTHETIC judicial dataset to CSV."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_synthetic_judicial_dataset(
        n_records=n_records,
        seed=seed,
        cutoff_date=cutoff_date,
    )
    df.to_csv(output_path, index=False)
    return df
