"""leakage-check train.csv test.csv --group patient_id [--features age,bmi] [--threshold 0.98]

Exit code 1 if any leak is found, so it can gate a CI pipeline.
"""
from __future__ import annotations

import argparse
import csv
import sys

import numpy as np

from . import group_overlap, near_duplicates


def read(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        sys.exit(f"{path}: no rows")
    return rows


def numeric(rows, cols):
    try:
        return np.array([[float(r[c]) for c in cols] for r in rows], dtype=np.float32)
    except KeyError as e:
        sys.exit(f"missing column {e}")
    except ValueError as e:
        sys.exit(f"non-numeric feature value: {e}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="leakage-check", description="Find train/test leakage between two CSV files.")
    ap.add_argument("train"); ap.add_argument("test")
    ap.add_argument("--group", help="column holding the group id (patient, user, drive, session)")
    ap.add_argument("--features", help="comma-separated numeric columns for the near-duplicate check")
    ap.add_argument("--threshold", type=float, default=0.98, help="cosine similarity counted as a near-copy")
    a = ap.parse_args(argv)
    if not a.group and not a.features:
        ap.error("give --group, --features, or both")
    tr, te = read(a.train), read(a.test)
    leaked = False
    if a.group:
        if a.group not in tr[0] or a.group not in te[0]:
            sys.exit(f"column {a.group!r} not in both files")
        r = group_overlap([x[a.group] for x in tr], [x[a.group] for x in te])
        print(r); leaked |= not r.ok
    if a.features:
        cols = [c.strip() for c in a.features.split(",")]
        r = near_duplicates(numeric(tr, cols), numeric(te, cols), a.threshold)
        print(r); leaked |= not r.ok
    return 1 if leaked else 0


if __name__ == "__main__":
    sys.exit(main())
