"""Benchmark identical review budgets on two chronological ULB holdout windows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import sklearn

if __package__:
    from .benchmark_real_data import (
        DEFAULT_DATA_PATH, OPENML_URL, build_features, load_dataset, make_models, time_split,
    )
else:
    from benchmark_real_data import (
        DEFAULT_DATA_PATH, OPENML_URL, build_features, load_dataset, make_models, time_split,
    )

CAPACITIES = (25, 50, 100)


def review_at_capacity(labels, scores, limit):
    """Rank a completed window, breaking ties by original time order."""
    y, p = np.asarray(labels), np.asarray(scores)
    if (
        y.ndim != 1 or p.shape != y.shape or not np.isfinite(p).all()
        or not np.isin(y, [0, 1]).all() or not 0 < limit <= len(y)
    ):
        raise ValueError("Invalid labels, scores, or review capacity")
    ranked = np.argsort(-p, kind="stable")[:limit]
    detected, fraud = int(y[ranked].sum()), int(y.sum())
    return {
        "reviewed": limit, "fraud_detected": detected,
        "false_alarms": limit - detected, "fraud_missed": fraud - detected,
        "precision": detected / limit,
        "recall": detected / fraud if fraud else None,
    }


def holdout_windows(holdout):
    # Keep equal timestamps on the same side of the boundary.
    midpoint = holdout["Time"].iloc[len(holdout) // 2]
    early = holdout[holdout["Time"] < midpoint]
    late = holdout[holdout["Time"] >= midpoint]
    if min(len(early), len(late)) < max(CAPACITIES):
        raise ValueError("Holdout cannot supply both fixed review windows")
    return {"early": early, "late": late}


def compare(df):
    train, validation, holdout = time_split(df)
    windows = holdout_windows(holdout)
    result = {
        "dataset": OPENML_URL,
        "scikit_learn": sklearn.__version__,
        "policy": "Retrospective per-window ranking; stable ties; no threshold tuning",
        "training_rows": len(train),
        "validation_rows_not_used_for_fitting_or_tuning": len(validation),
        "holdout_rows": len(holdout),
        "holdout_positives": int(holdout["Class"].sum()),
        "capacities_per_window": list(CAPACITIES),
        "windows": {
            key: {
                "rows": len(window),
                "positives": int(window["Class"].sum()),
                "time_range_seconds": [int(window["Time"].min()), int(window["Time"].max())],
                "models": {},
            }
            for key, window in windows.items()
        },
    }
    train_features = build_features(train)
    for name, model in make_models().items():
        model.fit(train_features, train["Class"])
        for key, window in windows.items():
            scores = model.predict_proba(build_features(window))[:, 1]
            result["windows"][key]["models"][name] = [
                review_at_capacity(window["Class"], scores, capacity)
                for capacity in CAPACITIES
            ]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(DEFAULT_DATA_PATH), help="ARFF path or - for stdin")
    parser.add_argument("--output", type=Path, help="write aggregate JSON (default: stdout)")
    args = parser.parse_args()
    df = load_dataset(sys.stdin if args.data == "-" else Path(args.data))
    if (len(df), int(df["Class"].sum())) != (284807, 492):
        raise SystemExit("Dataset does not match the ULB benchmark row and label counts.")
    output = json.dumps(compare(df), indent=2) + "\n"
    if args.output:
        args.output.write_text(output, encoding="utf-8")
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
