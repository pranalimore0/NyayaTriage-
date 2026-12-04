"""CLI script to generate the SYNTHETIC judicial dataset for NyayaTriage."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from nyayatriage.data.synthetic_generator import (
    DEFAULT_NUM_RECORDS,
    DEFAULT_SEED,
    OBSERVATION_CUTOFF,
    save_synthetic_dataset,
)

DEFAULT_OUTPUT_CSV = REPO_ROOT / "data" / "synthetic" / "nyayatriage_synthetic_cases.csv"
DEFAULT_NOTICE_MD = REPO_ROOT / "data" / "synthetic" / "README_SYNTHETIC_DATA.md"


def write_synthetic_notice(notice_path: Path, n_records: int, seed: int) -> None:
    """Write a companion notice clearly labeling the dataset as SYNTHETIC."""
    notice_path.parent.mkdir(parents=True, exist_ok=True)
    content = f"""# SYNTHETIC Dataset Notice

**LABEL: 100% SYNTHETIC DATA — NOT REAL JUDICIAL RECORDS**

- **File:** `nyayatriage_synthetic_cases.csv`
- **Records:** {n_records:,}
- **Random Seed:** `{seed}`
- **Filing Date Range:** `2010-01-01` to `2018-12-31`
- **Common Observation Cutoff:** `{OBSERVATION_CUTOFF.isoformat()}` (September 30, 2020)

## Important Disclaimers

1. **Demonstration Assumption:** The observation cutoff of September 30, 2020 (`{OBSERVATION_CUTOFF.isoformat()}`) is a demonstration assumption used to right-censor synthetic survival durations. It is **not** a verified Development Data Lab (DDL) extraction date.
2. **Not Empirical Statistics:** While the column schema is inspired by the DDL India Judicial Data structure, all values, survival times, adjournment counts, urgency flags, and disposal outcomes are synthetically generated and **do not represent actual Indian judicial statistics**.
"""
    notice_path.write_text(content, encoding="utf-8")


def main() -> None:
    df = save_synthetic_dataset(
        output_path=DEFAULT_OUTPUT_CSV,
        n_records=DEFAULT_NUM_RECORDS,
        seed=DEFAULT_SEED,
        cutoff_date=OBSERVATION_CUTOFF,
    )
    write_synthetic_notice(DEFAULT_NOTICE_MD, len(df), DEFAULT_SEED)

    n_disposed = int((df["event"] == 1).sum())
    n_pending = int((df["event"] == 0).sum())
    print(f"[SYNTHETIC DATA GENERATED] {DEFAULT_OUTPUT_CSV}")
    print(f"Records: {len(df)} | Disposed (event=1): {n_disposed} | Pending (event=0): {n_pending}")
    print(f"Seed: {DEFAULT_SEED} | Observation Cutoff (demonstration): {OBSERVATION_CUTOFF.isoformat()}")


if __name__ == "__main__":
    main()
