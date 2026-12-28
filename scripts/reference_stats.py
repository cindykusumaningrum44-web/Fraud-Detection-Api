"""Write models/reference_stats.json - the distribution the training data had.

The file is the baseline for scripts/drift_report.py: any new batch of traffic can
be compared against it to see whether the inputs moved.

Usage:
    python scripts/reference_stats.py --csv data/fraudTrain.csv --rows 200000
"""

import argparse
import json
import os

import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

NUMERIC = ("amt", "city_pop", "merch_lat", "merch_long")
CATEGORICAL = ("category", "gender", "state", "job")

# job has ~500 titles with ~0.4% each. Kept as-is, every title missing from the
# reference would count as a full-size unseen category and PSI would explode, so
# anything below this share is folded into "__other__" on both sides.
RARE_SHARE = 0.01


def collapse(props: dict, min_share: float = RARE_SHARE) -> dict:
    """Fold the long tail of a proportion map into one "__other__" bucket."""
    kept = {k: v for k, v in props.items() if v >= min_share}
    other = sum(v for v in props.values() if v < min_share)
    if other:
        kept["__other__"] = other
    return kept


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="data/fraudTrain.csv")
    parser.add_argument("--rows", type=int, default=200_000)
    parser.add_argument("--out", default="models/reference_stats.json")
    args = parser.parse_args()

    df = pd.read_csv(os.path.join(BASE_DIR, args.csv), nrows=args.rows)

    stats = {
        "source": args.csv,
        "rows": int(len(df)),
        "numeric": {},
        "categorical": {},
    }
    for col in NUMERIC:
        if col in df:
            stats["numeric"][col] = {
                "mean": float(df[col].mean()),
                "std": float(df[col].std()),
                "p50": float(df[col].median()),
            }
    for col in CATEGORICAL:
        if col in df:
            props = df[col].astype(str).value_counts(normalize=True).to_dict()
            stats["categorical"][col] = {k: float(v) for k, v in collapse(props).items()}

    out_path = os.path.join(BASE_DIR, args.out)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print(f"wrote {args.out} from {len(df):,} rows of {args.csv}")


if __name__ == "__main__":
    main()
