"""Score the model on fraudTest.csv - the whole file, once, at the very end.

fraudTest.csv is the future: 2020-06-21 .. 2020-12-31, never opened by
scripts/train.py. Here it is only *scored*: no threshold, no calibrator and no
model choice is derived from this file. Everything that is a decision was
already fixed on the validation window (see models/thresholds.json, written by
scripts/train.py).

Reported as-is on real prevalence: 0.386% fraud in 555,719 rows. No reweighting
and no sampling, so the PR-AUC can be compared with the baseline (which is the
fraud rate itself).

Usage:
    python scripts/eval_model.py                        # models/ -> models/metrics.json
    python scripts/eval_model.py --model-dir models/candidate
"""

import argparse
import json
import os
import sys
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from features.feature_builder import FEATURE_COLUMNS, build_features_frame
from scripts.train import REVIEW_COST_USD, THRESHOLD_GRID, to_api_frame

TEST_CSV = "data/fraudTest.csv"
CHUNK = 100_000


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="models")
    parser.add_argument("--test-csv", default=TEST_CSV)
    args = parser.parse_args()

    model_dir = args.model_dir
    pre = joblib.load(os.path.join(model_dir, "preprocessor.joblib"))
    model = joblib.load(os.path.join(model_dir, "ensemble.joblib"))
    calibrator_path = os.path.join(model_dir, "calibrator.joblib")
    calibrator = joblib.load(calibrator_path) if os.path.exists(calibrator_path) else None
    thresholds_path = os.path.join(model_dir, "thresholds.json")
    thresholds = {}
    if os.path.exists(thresholds_path):
        with open(thresholds_path, encoding="utf-8") as f:
            thresholds = json.load(f)

    df = pd.read_csv(args.test_csv)
    df["trans_date_trans_time"] = pd.to_datetime(df["trans_date_trans_time"], errors="coerce")
    print(f"fraudTest.csv: {len(df):,} rows, fraud {df['is_fraud'].mean():.4%}, "
          f"{df.trans_date_trans_time.min()} .. {df.trans_date_trans_time.max()}")

    # ---- score the whole test file in chunks (memory) ----
    p = np.empty(len(df), dtype=float)
    p_cal = np.empty(len(df), dtype=float)
    for start in range(0, len(df), CHUNK):
        stop = min(start + CHUNK, len(df))
        X = build_features_frame(to_api_frame(df.iloc[start:stop]))
        Xt = pre.transform(X)
        chunk_p = model.predict_proba(Xt)[:, 1]
        p[start:stop] = chunk_p
        p_cal[start:stop] = (
            np.clip(calibrator.predict(chunk_p), 0.0, 1.0) if calibrator is not None else chunk_p
        )
        print(f"  scored {stop:,}/{len(df):,}", end="\r")
    print()

    y = df["is_fraud"].to_numpy()
    amt = df["amt"].to_numpy()
    mean_fraud_amount = float(amt[y == 1].mean())

    metrics = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "script": "scripts/eval_model.py",
        "model_dir": model_dir,
        "test_file": "data/fraudTest.csv",
        "test_rows": int(len(df)),
        "test_from": str(df.trans_date_trans_time.min()),
        "test_to": str(df.trans_date_trans_time.max()),
        "test_fraud_rows": int(y.sum()),
        "test_fraud_rate": round(float(y.mean()), 6),
        "features": FEATURE_COLUMNS,
        "auc_roc": round(float(roc_auc_score(y, p)), 4),
        "pr_auc": round(float(average_precision_score(y, p)), 4),
        "pr_auc_baseline": round(float(y.mean()), 4),
        "brier_raw": round(float(((p - y) ** 2).mean()), 6),
        "brier_calibrated": round(float(((p_cal - y) ** 2).mean()), 6),
        "thresholds": thresholds,
        "assumptions": {
            "currency": "USD",
            "review_cost_usd": REVIEW_COST_USD,
            "mean_fraud_amount_usd": round(mean_fraud_amount, 2),
        },
        "candidate_thresholds": [],
        "calibration": [],
    }

    print(f"\nAUC-ROC   : {metrics['auc_roc']:.4f}")
    print(f"PR-AUC    : {metrics['pr_auc']:.4f}  (baseline acak = {metrics['pr_auc_baseline']:.4f})")
    print(f"Brier     : raw {metrics['brier_raw']:.6f} | terkalibrasi {metrics['brier_calibrated']:.6f}")

    print("\nthreshold | reviews | precision | recall | fraud lolos | cost (USD)")
    for thr in THRESHOLD_GRID:
        flag = p >= thr
        tp = int((flag & (y == 1)).sum())
        fp = int((flag & (y == 0)).sum())
        fn = int((~flag & (y == 1)).sum())
        reviews = tp + fp
        prec = tp / reviews if reviews else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        cost = fn * mean_fraud_amount + fp * REVIEW_COST_USD
        rows = {
            "threshold": float(thr),
            "reviews": reviews,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "missed_fraud": fn,
            "cost_usd": round(float(cost), 2),
        }
        metrics["candidate_thresholds"].append(rows)
        mark = ""
        if thresholds and abs(thr - float(thresholds.get("review", -1))) < 1e-9:
            mark = "  <- review"
        if thresholds and abs(thr - float(thresholds.get("block", -1))) < 1e-9:
            mark = "  <- block"
        print(f"   {thr:.2f}   | {reviews:>7,}  | {prec:8.3f}  | {rec:.3f}  | {fn:>5,}  | {cost:>14,.2f}{mark}")

    # decision table at the thresholds that were picked on validation
    if thresholds:
        review_t = float(thresholds["review"])
        block_t = float(thresholds["block"])
        block = p >= block_t
        review = (p >= review_t) & ~block
        allow = ~(block | review)
        metrics["decisions"] = {
            "review_threshold": review_t,
            "block_threshold": block_t,
            "block": {"rows": int(block.sum()), "fraud": int((block & (y == 1)).sum())},
            "review": {"rows": int(review.sum()), "fraud": int((review & (y == 1)).sum())},
            "allow": {"rows": int(allow.sum()), "fraud": int((allow & (y == 1)).sum())},
        }
        print(f"\nkeputusan di ambang validation (review {review_t:.2f} / block {block_t:.2f}):")
        for name in ("block", "review", "allow"):
            d = metrics["decisions"][name]
            share = d["fraud"] / max(1, d["rows"])
            print(f"  {name:>6}: {d['rows']:>8,} transaksi | {d['fraud']:>5,} fraud "
                  f"({share:.2%} dari baris di grup ini)")

    print("\nkalibrasi (rata-rata prediksi terkalibrasi vs aktual):")
    for lo, hi in [(0, .05), (.05, .2), (.2, .4), (.4, .6), (.6, .8), (.8, 1.01)]:
        m = (p_cal >= lo) & (p_cal < hi)
        if m.sum():
            actual = float(y[m].mean())
            print(f"  p {lo:.2f}-{hi:.2f}: n={int(m.sum()):>7,} | prediksi {p_cal[m].mean():.4f} | aktual {actual:.4f}")
            metrics["calibration"].append({
                "bucket": f"{lo:.2f}-{hi:.2f}",
                "rows": int(m.sum()),
                "predicted_mean": round(float(p_cal[m].mean()), 4),
                "actual": round(actual, 4),
            })

    out_path = os.path.join(model_dir, "metrics.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nmetrik ditulis ke {out_path}")


if __name__ == "__main__":
    main()
