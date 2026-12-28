"""Fail the build when a locust run is slower or less reliable than agreed.

Usage:
    python scripts/check_load.py load_results_stats.csv

Thresholds: p95 of /predict <= 100 ms, zero failed requests.
"""

import sys

import pandas as pd

P95_LIMIT_MS = 100.0


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: python scripts/check_load.py <locust stats csv>")

    df = pd.read_csv(sys.argv[1])
    aggregated = df[df["Name"].astype(str).str.lower() == "aggregated"]
    row = aggregated.iloc[0] if len(aggregated) else df.iloc[0]

    p95 = float(row["95%ile"])
    failures = int(row["Failure Count"])
    requests = int(row["Request Count"])

    print(f"requests {requests:,} | failures {failures} | p95 {p95:.0f} ms")

    problems = []
    if p95 > P95_LIMIT_MS:
        problems.append(f"p95 {p95:.0f} ms > {P95_LIMIT_MS:.0f} ms")
    if failures:
        problems.append(f"{failures} failed requests")

    if problems:
        raise SystemExit("load test failed: " + "; ".join(problems))
    print("load test passed")


if __name__ == "__main__":
    main()
