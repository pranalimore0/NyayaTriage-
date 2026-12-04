"""Validation script for the NyayaTriage SYNTHETIC judicial dataset."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from nyayatriage.data.synthetic_generator import (
    DEFAULT_NUM_RECORDS,
    FILING_END_DATE,
    FILING_START_DATE,
    OBSERVATION_CUTOFF,
    REQUIRED_COLUMNS,
)

DEFAULT_CSV_PATH = REPO_ROOT / "data" / "synthetic" / "nyayatriage_synthetic_cases.csv"


def validate_dataset(csv_path: Path = DEFAULT_CSV_PATH) -> tuple[bool, list[str]]:
    """Run all structural, survival, and date-consistency checks on the CSV."""
    if not csv_path.exists():
        return False, [f"FAIL: Dataset file not found at {csv_path}"]

    df = pd.read_csv(csv_path, keep_default_na=True)
    report: list[str] = []
    all_passed = True

    def record_check(name: str, passed: bool, detail: str = "") -> None:
        nonlocal all_passed
        status = "PASS" if passed else "FAIL"
        if not passed:
            all_passed = False
        suffix = f" ({detail})" if detail else ""
        report.append(f"[{status}] {name}{suffix}")

    # 1. Exact column check
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    extra_cols = [c for c in df.columns if c not in REQUIRED_COLUMNS]
    record_check(
        "Required columns present",
        len(missing_cols) == 0 and len(extra_cols) == 0,
        f"missing={missing_cols}, extra={extra_cols}",
    )

    # 2. Exactly 10,000 records
    record_check(
        f"Exactly {DEFAULT_NUM_RECORDS:,} records",
        len(df) == DEFAULT_NUM_RECORDS,
        f"found={len(df):,}",
    )

    # 3. Unique case IDs and SYNTHETIC labeling
    n_unique_ids = int(df["ddl_case_id"].nunique(dropna=True))
    has_synthetic_prefix = bool(df["ddl_case_id"].astype(str).str.startswith("SYNTHETIC-").all())
    record_check(
        "Unique case IDs",
        n_unique_ids == len(df) and df["ddl_case_id"].notna().all(),
        f"unique={n_unique_ids:,}/{len(df):,}",
    )
    record_check(
        "Records clearly labeled SYNTHETIC",
        has_synthetic_prefix,
        "ddl_case_id prefix='SYNTHETIC-'",
    )

    # Parse dates
    filing = pd.to_datetime(df["date_of_filing"], errors="coerce")
    decision = pd.to_datetime(df["date_of_decision"], errors="coerce")
    first_list = pd.to_datetime(df["date_first_list"], errors="coerce")
    last_list = pd.to_datetime(df["date_last_list"], errors="coerce")
    next_list = pd.to_datetime(df["date_next_list"], errors="coerce")

    # 4. No missing filing dates & range 2010-2018
    in_filing_range = bool(
        filing.notna().all()
        and (filing >= pd.Timestamp(FILING_START_DATE)).all()
        and (filing <= pd.Timestamp(FILING_END_DATE)).all()
    )
    record_check(
        "No missing filing dates (within 2010-01-01 to 2018-12-31)",
        in_filing_range,
        f"min={filing.min().date()}, max={filing.max().date()}",
    )

    # 5. Event indicator validity
    valid_event_values = bool(df["event"].isin([0, 1]).all())
    disposed_mask = df["event"] == 1
    pending_mask = df["event"] == 0

    # 6. Pending cases have missing decision dates
    pending_missing_decision = bool(decision.loc[pending_mask].isna().all())
    record_check(
        "Pending cases (event=0) have missing decision dates",
        pending_missing_decision,
        f"pending_count={int(pending_mask.sum()):,}",
    )

    # 7. Disposed cases have valid decision dates <= cutoff
    cutoff_ts = pd.Timestamp(OBSERVATION_CUTOFF)
    disposed_valid_decision = bool(
        decision.loc[disposed_mask].notna().all()
        and (decision.loc[disposed_mask] <= cutoff_ts).all()
    )
    record_check(
        "Disposed cases (event=1) have valid decision dates <= 2020-09-30",
        disposed_valid_decision,
        f"disposed_count={int(disposed_mask.sum()):,}",
    )

    # 8. Event indicators match decision date presence
    event_matches_decision = bool(
        valid_event_values and ((df["event"] == 1) == decision.notna()).all()
    )
    record_check(
        "Event indicators consistent with decision dates",
        event_matches_decision,
    )

    # 9. Duration calculations are positive and exact
    expected_end = decision.where(disposed_mask, cutoff_ts)
    expected_duration = (expected_end - filing).dt.days
    positive_duration = bool((df["duration_days"] > 0).all())
    exact_duration = bool((df["duration_days"] == expected_duration).all())
    record_check(
        "Duration is strictly positive",
        positive_duration,
        f"min={int(df['duration_days'].min())} days, max={int(df['duration_days'].max())} days",
    )
    record_check(
        "Duration calculations match (end_date - date_of_filing)",
        exact_duration,
    )

    # 10. No inverted dates
    no_inverted_dates = bool(
        first_list.notna().all()
        and last_list.notna().all()
        and (filing <= first_list).all()
        and (first_list <= last_list).all()
        and (last_list <= expected_end).all()
        and next_list.loc[disposed_mask].isna().all()
        and (
            next_list.loc[pending_mask].isna()
            | (next_list.loc[pending_mask] >= last_list.loc[pending_mask])
        ).all()
    )
    record_check(
        "No inverted dates (filing <= first_list <= last_list <= end_date; next_list >= last_list for pending)",
        no_inverted_dates,
    )

    return all_passed, report


def main() -> int:
    passed, report = validate_dataset(DEFAULT_CSV_PATH)
    print(f"Validation target (SYNTHETIC): {DEFAULT_CSV_PATH}")
    print("-" * 72)
    for line in report:
        print(line)
    print("-" * 72)
    print("OVERALL RESULT:", "ALL CHECKS PASSED" if passed else "VALIDATION FAILED")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
