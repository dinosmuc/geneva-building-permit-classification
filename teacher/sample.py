"""Store the teacher's input as CSV: a stratified sample of labelled validation records for the
pilot, every labelled validation record with --validation, or every record of the unlabelled pool
with --pool for the full run.

    uv run python teacher/sample.py                ->  data/teacher/pilot.csv
    uv run python teacher/sample.py --validation   ->  data/teacher/validation.csv
    uv run python teacher/sample.py --pool         ->  data/teacher/pool.csv
"""

import sys

import pandas as pd

from geneva_permits.config import PROJECT_ROOT
from geneva_permits.splits import POOL, VALIDATION, load_splits

PER_CLASS = 100  # AFF has only 30 validation records, so all of them are taken
SEED = 13
OUT_DIR = PROJECT_ROOT / "data" / "teacher"


def main(option=""):
    splits = load_splits().rename(columns={"DESCRIPTION": "description"}).sort_values("record_key")
    validation = splits[splits["partition"].eq(VALIDATION)]
    if option == "--pool":
        rows = splits.loc[splits["partition"].eq(POOL), ["record_key", "description"]]
        path = OUT_DIR / "pool.csv"
    elif option == "--validation":
        rows = validation[["record_key", "label", "description"]]
        path = OUT_DIR / "validation.csv"
    else:
        rows = pd.concat(
            group.sample(n=min(PER_CLASS, len(group)), random_state=SEED)
            for _, group in validation.groupby("label")
        )[["record_key", "label", "description"]]
        path = OUT_DIR / "pilot.csv"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows.to_csv(path, index=False, lineterminator="\n")
    print(f"wrote {len(rows)} records: {path}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
