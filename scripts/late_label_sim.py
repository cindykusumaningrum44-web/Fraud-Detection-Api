"""What a late label does to your ability to measure the model.

Fraud labels arrive days after the transaction. This script scores the test file
once, then reports recall per week together with the day that week's labels would
finally be usable. The point: on any given day, the newest week is always blind.

Usage:
    python scripts/late_label_sim.py
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from scripts.monthly_performance import TEST_CSV, score  # noqa: E402

LABEL_DELAY_DAYS = 7
RECALL_FLOOR = 0.80


def weekly_table(df: pd.DataFrame, p: np.ndarray, review_t: float) -> list:
    y = df["is_fraud"].to_numpy()
    flagged = p >= review_t
    weeks = df["trans_date_trans_time"].dt.to_period("W")

    rows = []
    for week in sorted(weeks.dropna().unique()):
        mask = (weeks == week).to_numpy()
        w_y, w_flag = y[mask], flagged[mask]
        tp = int((w_flag & (w_y == 1)).sum())
        fn = int((~w_flag & (w_y == 1)).sum())
        rows.append(
            {
                "week": str(week),
                "rows": int(mask.sum()),
                "fraud": int(w_y.sum()),
                "recall": round(tp / (tp + fn), 4) if (tp + fn) else None,
                "labels_usable_from": str(
                    (week.end_time + pd.Timedelta(days=LABEL_DELAY_DAYS)).date()
                ),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default=os.path.join(BASE_DIR, "models"))
    parser.add_argument("--csv", default=TEST_CSV)
    args = parser.parse_args()

    with open(os.path.join(args.model_dir, "thresholds.json"), encoding="utf-8") as f:
        review_t = float(json.load(f)["review"])

    df, p = score(args.model_dir, args.csv)
    rows = weekly_table(df, p, review_t)

    print(f"review threshold {review_t:.2f} | label delay {LABEL_DELAY_DAYS} days\n")
    print(f"{'week':<12} {'rows':>7} {'fraud':>6} {'recall':>7}  labels usable from")
    for r in rows:
        recall = "   n/a" if r["recall"] is None else f"{r['recall']:.3f}"
        print(f"{r['week']:<12} {r['rows']:>7,} {r['fraud']:>6,} {recall:>7}  "
              f"{r['labels_usable_from']}")

    scored = [r for r in rows if r["recall"] is not None]
    below = [r for r in scored if r["recall"] < RECALL_FLOOR]
    print()
    if below:
        first = below[0]
        print(f"first week under {RECALL_FLOOR:.0%} recall: {first['week']} "
              f"({first['recall']:.3f}), usable from {first['labels_usable_from']}")
    else:
        print(f"recall never dropped below {RECALL_FLOOR:.0%} in this file "
              f"({len(scored)} weeks checked)")
    print(
        f"with a {LABEL_DELAY_DAYS}-day label delay, the newest week can never be "
        "measured on the day it happens"
    )


if __name__ == "__main__":
    main()
