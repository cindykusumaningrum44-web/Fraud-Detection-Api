"""Recall, precision and cost per calendar month on the held-out test file.

metrics.json only has one aggregate number for the whole test period. Fraud is not
spread evenly over the year, so the monthly view answers "did the model get worse
in any particular month", which is what a drift alarm would ask.

Usage:
    python scripts/monthly_performance.py
"""

import argparse
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from features.feature_builder import build_features_frame  # noqa: E402
from scripts.train import REVIEW_COST_USD, to_api_frame  # noqa: E402

TEST_CSV = os.path.join(BASE_DIR, "data", "fraudTest.csv")
REPORT = os.path.join(BASE_DIR, "artifacts", "reports", "monthly-performance.html")
CHUNK = 100_000


def score(model_dir: str, csv_path: str):
    pre = joblib.load(os.path.join(model_dir, "preprocessor.joblib"))
    model = joblib.load(os.path.join(model_dir, "ensemble.joblib"))

    df = pd.read_csv(csv_path)
    df["trans_date_trans_time"] = pd.to_datetime(df["trans_date_trans_time"], errors="coerce")

    p = np.empty(len(df), dtype=float)
    for start in range(0, len(df), CHUNK):
        stop = min(start + CHUNK, len(df))
        X = build_features_frame(to_api_frame(df.iloc[start:stop]))
        p[start:stop] = model.predict_proba(pre.transform(X))[:, 1]
        print(f"  scored {stop:,}/{len(df):,}", end="\r")
    print()
    return df, p


def monthly_table(df: pd.DataFrame, p: np.ndarray, review_t: float) -> list:
    y = df["is_fraud"].to_numpy()
    amount = df["amt"].to_numpy()
    mean_fraud_amount = float(amount[y == 1].mean()) if (y == 1).any() else 0.0
    flagged = p >= review_t

    months = df["trans_date_trans_time"].dt.strftime("%Y-%m")
    rows = []
    for month in sorted(months.dropna().unique()):
        mask = (months == month).to_numpy()
        m_y, m_flag = y[mask], flagged[mask]
        tp = int((m_flag & (m_y == 1)).sum())
        fp = int((m_flag & (m_y == 0)).sum())
        fn = int((~m_flag & (m_y == 1)).sum())
        rows.append(
            {
                "month": month,
                "rows": int(mask.sum()),
                "fraud": int(m_y.sum()),
                "flagged": tp + fp,
                "precision": round(tp / (tp + fp), 4) if (tp + fp) else 0.0,
                "recall": round(tp / (tp + fn), 4) if (tp + fn) else 0.0,
                "missed_fraud": fn,
                "cost_usd": round(fn * mean_fraud_amount + fp * REVIEW_COST_USD, 2),
            }
        )
    return rows


def write_report(rows: list, review_t: float) -> str:
    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    body = "".join(
        f"<tr><td>{r['month']}</td><td>{r['rows']:,}</td><td>{r['fraud']:,}</td>"
        f"<td>{r['flagged']:,}</td><td>{r['precision']:.3f}</td><td>{r['recall']:.3f}</td>"
        f"<td>{r['missed_fraud']:,}</td><td>${r['cost_usd']:,.2f}</td></tr>"
        for r in rows
    )
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write(
            "<!doctype html><meta charset=utf-8><title>Monthly performance</title>"
            "<style>body{font:15px system-ui;padding:32px}table{border-collapse:collapse}"
            "td,th{padding:6px 14px;border-bottom:1px solid #ddd;text-align:left}</style>"
            "<h1>Monthly performance (test file)</h1>"
            f"<p>Decision threshold: {review_t:.2f} (review and block counted as flagged)</p>"
            "<table><tr><th>Month</th><th>Rows</th><th>Fraud</th><th>Flagged</th>"
            "<th>Precision</th><th>Recall</th><th>Fraud missed</th><th>Cost</th></tr>"
            f"{body}</table>"
        )
    return REPORT


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default=os.path.join(BASE_DIR, "models"))
    parser.add_argument("--csv", default=TEST_CSV)
    args = parser.parse_args()

    thresholds_path = os.path.join(args.model_dir, "thresholds.json")
    with open(thresholds_path, encoding="utf-8") as f:
        review_t = float(json.load(f)["review"])

    df, p = score(args.model_dir, args.csv)
    rows = monthly_table(df, p, review_t)

    print(f"{'month':<9} {'rows':>8} {'fraud':>6} {'flagged':>8} {'precision':>9} "
          f"{'recall':>7} {'missed':>7} {'cost':>12}")
    for r in rows:
        print(f"{r['month']:<9} {r['rows']:>8,} {r['fraud']:>6,} {r['flagged']:>8,} "
              f"{r['precision']:>9.3f} {r['recall']:>7.3f} {r['missed_fraud']:>7,} "
              f"{r['cost_usd']:>12,.2f}")

    print(f"wrote {os.path.relpath(write_report(rows, review_t), BASE_DIR)}")


if __name__ == "__main__":
    main()
