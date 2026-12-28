"""Population Stability Index between the reference stats and a new CSV.

PSI < 0.1   : the distribution still looks the same
0.1 .. 0.2  : it is moving
> 0.2       : it changed, worth a look

Usage:
    python scripts/drift_report.py --csv data/fraudTest.csv
"""

import argparse
import json
import math
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.reference_stats import collapse  # noqa: E402

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REFERENCE = os.path.join(BASE_DIR, "models", "reference_stats.json")
REPORT = os.path.join(BASE_DIR, "artifacts", "reports", "drift.html")

DRIFT_LIMIT = 0.2
DRIFT_FLAG = "<- drifted"


def psi_from_proportions(expected: dict, actual: dict) -> float:
    """PSI between two probability maps (category -> share of the rows)."""
    total = 0.0
    for key in set(expected) | set(actual):
        e = max(expected.get(key, 0.0), 1e-6)
        a = max(actual.get(key, 0.0), 1e-6)
        total += (a - e) * math.log(a / e)
    return total


def compare(df: pd.DataFrame, reference: dict) -> list:
    """Returns [(column, psi)] sorted from the largest drift down."""
    rows = []
    for col, expected in reference.get("categorical", {}).items():
        if col in df:
            props = df[col].astype(str).value_counts(normalize=True).to_dict()
            actual = collapse(props)
            rows.append((col, psi_from_proportions(expected, actual)))
    rows.sort(key=lambda r: r[1], reverse=True)
    return rows


def write_report(rows: list, reference: dict, csv_name: str, n_rows: int) -> str:
    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    table = "".join(
        f"<tr><td>{col}</td><td>{value:.3f}</td>"
        f"<td>{'drifted' if value > DRIFT_LIMIT else 'similar'}</td></tr>"
        for col, value in rows
    )
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write(
            "<!doctype html><meta charset=utf-8><title>Drift report</title>"
            "<style>body{font:15px system-ui;padding:32px}"
            "table{border-collapse:collapse}td,th{padding:6px 14px;"
            "border-bottom:1px solid #ddd;text-align:left}</style>"
            "<h1>Drift report (PSI)</h1>"
            f"<p>Reference: {reference['source']} ({reference['rows']:,} rows) &middot; "
            f"Compared: {csv_name} ({n_rows:,} rows)</p>"
            "<table><tr><th>Column</th><th>PSI</th><th>Status</th></tr>"
            f"{table}</table>"
        )
    return REPORT


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="data/fraudTest.csv")
    parser.add_argument("--rows", type=int, default=200_000)
    args = parser.parse_args()

    if not os.path.exists(REFERENCE):
        raise SystemExit(
            "models/reference_stats.json is missing; run scripts/reference_stats.py first"
        )

    with open(REFERENCE, encoding="utf-8") as f:
        reference = json.load(f)

    df = pd.read_csv(os.path.join(BASE_DIR, args.csv), nrows=args.rows)
    rows = compare(df, reference)

    print("column             PSI")
    for col, value in rows:
        flag = DRIFT_FLAG if value > DRIFT_LIMIT else ""
        print(f"{col:<18} {value:6.3f} {flag}".rstrip())

    path = write_report(rows, reference, args.csv, len(df))
    print(f"wrote {os.path.relpath(path, BASE_DIR)}")


if __name__ == "__main__":
    main()
