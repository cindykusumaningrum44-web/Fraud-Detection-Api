"""True positive rate per group on the held-out test file.

BLOCK runs without a human, so a model that catches fraud for one group but not
the other is a decision nobody reviews. This reports TPR (equal opportunity) and
block rate per gender and per age band, and flags any gap above 0.10.

Usage:
    python scripts/fairness_report.py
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

REPORT = os.path.join(BASE_DIR, "artifacts", "reports", "fairness.html")
GAP_LIMIT = 0.10

AGE_BINS = [0, 30, 40, 50, 60, 200]
AGE_LABELS = ["under 30", "30-39", "40-49", "50-59", "60+"]


def group_rows(groups: pd.DataFrame, y: np.ndarray, p: np.ndarray, key: str, block_t: float) -> list:
    series = groups[key]
    rows = []
    for group in pd.unique(series.dropna()):
        mask = (series == group).to_numpy()
        g_y, g_p = y[mask], p[mask]
        fraud = int(g_y.sum())
        tp = int(((g_p >= block_t) & (g_y == 1)).sum())
        rows.append(
            {
                "group": str(group),
                "rows": int(mask.sum()),
                "fraud": fraud,
                "fraud_rate": round(fraud / int(mask.sum()), 5) if mask.sum() else 0.0,
                "tpr": round(tp / fraud, 4) if fraud else None,
                "block_rate": round(float((g_p >= block_t).mean()), 5),
            }
        )
    return rows


def build_groups(df: pd.DataFrame) -> pd.DataFrame:
    out = df[["gender"]].copy()
    born = pd.to_datetime(df["dob"], errors="coerce")
    age = (df["trans_date_trans_time"] - born).dt.days / 365.25
    out["age_band"] = pd.cut(age, bins=AGE_BINS, labels=AGE_LABELS)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default=os.path.join(BASE_DIR, "models"))
    parser.add_argument("--csv", default=TEST_CSV)
    args = parser.parse_args()

    with open(os.path.join(args.model_dir, "thresholds.json"), encoding="utf-8") as f:
        block_t = float(json.load(f)["block"])

    df, p = score(args.model_dir, args.csv)
    y = df["is_fraud"].to_numpy()
    groups = build_groups(df)

    gender_rows = group_rows(groups, y, p, "gender", block_t)
    age_rows = group_rows(groups, y, p, "age_band", block_t)

    def show(title: str, rows: list) -> str:
        print(f"\n{title} (block threshold {block_t:.2f})")
        print(f"{'group':<12} {'rows':>8} {'fraud':>6} {'TPR':>7} {'block rate':>11}")
        for r in rows:
            tpr = "n/a" if r["tpr"] is None else f"{r['tpr']:.3f}"
            print(f"{r['group']:<12} {r['rows']:>8,} {r['fraud']:>6,} {tpr:>7} "
                  f"{r['block_rate']:>11.3f}")
        values = [r["tpr"] for r in rows if r["tpr"] is not None]
        gap = (max(values) - min(values)) if len(values) > 1 else 0.0
        print(f"TPR gap between groups: {gap:.3f}"
              f"{'  <- above ' + str(GAP_LIMIT) if gap > GAP_LIMIT else ''}")
        return gap

    gap_gender = show("gender", gender_rows)
    gap_age = show("age band", age_rows)

    os.makedirs(os.path.dirname(REPORT), exist_ok=True)

    def table(rows: list) -> str:
        cells = []
        for r in rows:
            tpr = "n/a" if r["tpr"] is None else f"{r['tpr']:.3f}"
            cells.append(
                f"<tr><td>{r['group']}</td><td>{r['rows']:,}</td><td>{r['fraud']:,}</td>"
                f"<td>{tpr}</td><td>{r['block_rate']:.3f}</td></tr>"
            )
        return "".join(cells)

    with open(REPORT, "w", encoding="utf-8") as f:
        f.write(
            "<!doctype html><meta charset=utf-8><title>Fairness report</title>"
            "<style>body{font:15px system-ui;padding:32px}table{border-collapse:collapse}"
            "td,th{padding:6px 14px;border-bottom:1px solid #ddd;text-align:left}"
            ".warn{color:#b85c58;font-weight:600}</style>"
            "<h1>Fairness report</h1>"
            f"<p>Block threshold {block_t:.2f}. TPR = share of real fraud that gets blocked.</p>"
            "<h2>By gender</h2><table><tr><th>Group</th><th>Rows</th><th>Fraud</th>"
            f"<th>TPR</th><th>Block rate</th></tr>{table(gender_rows)}</table>"
            f"<p class=\"{'warn' if gap_gender > GAP_LIMIT else ''}\">TPR gap: {gap_gender:.3f}</p>"
            "<h2>By age band</h2><table><tr><th>Group</th><th>Rows</th><th>Fraud</th>"
            f"<th>TPR</th><th>Block rate</th></tr>{table(age_rows)}</table>"
            f"<p class=\"{'warn' if gap_age > GAP_LIMIT else ''}\">TPR gap: {gap_age:.3f}</p>"
        )
    print(f"\nwrote {os.path.relpath(REPORT, BASE_DIR)}")


if __name__ == "__main__":
    main()
