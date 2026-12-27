"""Retrain the fraud model from fraudTrain.csv (Tahap 1: no leakage).

Rules this script enforces:

1. `data/fraudTrain.csv` is the only source of training and validation rows.
   `fraudTest.csv` is never opened here. It is scored once, at the end, by
   `scripts/eval_model.py` - nothing in this pipeline can tune itself against it.
2. The split is by TIME, not at random. Fraud patterns move with time, so a
   random split lets the model learn from the future. The newest VAL_FRACTION of
   fraudTrain becomes the validation window, and it is newer than all of train.
3. Validation is what chooses the calibrator and the thresholds. Test stays
   untouched until the final report.
4. Every feature comes from `features.feature_builder.build_features_frame`, the
   same code the API runs on one request, so the training input and the serving
   input cannot drift apart.

Usage:
    python scripts/train.py                      # full fraudTrain
    python scripts/train.py --rows 200000        # quick run while iterating
    python scripts/train.py --out models/candidate

Artifacts land in models/candidate/ on purpose: this script must not overwrite the
model that app.py loads. Promote by hand once the numbers look right.
"""

import argparse
import json
import os
import sys
import time
import zipfile
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from features.feature_builder import (
    CATEGORICAL_COLUMNS,
    FEATURE_COLUMNS,
    NUMERIC_COLUMNS,
    build_features_frame,
)

SEED = 42
TRAIN_CSV = "data/fraudTrain.csv"
ZIP_PATH = "data/kartik.zip"

# newest share of fraudTrain held out as validation
VAL_FRACTION = 0.15
# categories with fewer rows than this are pooled into one bucket, otherwise
# one-hot on zip code / city / merchant alone is a few thousand columns
MIN_CATEGORY_FREQUENCY = 50
# a manual review is assumed to cost about $1.56 (Rp 25,000 at 16,000)
REVIEW_COST_USD = 1.56
BLOCK_MIN_PRECISION = 0.90
THRESHOLD_GRID = np.round(np.arange(0.05, 1.0, 0.05), 2)


def load_training_frame(rows: int) -> pd.DataFrame:
    """Read fraudTrain.csv, pulling it out of data/kartik.zip if needed."""
    if not os.path.exists(TRAIN_CSV):
        if not os.path.exists(ZIP_PATH):
            raise FileNotFoundError(
                f"{TRAIN_CSV} not found and {ZIP_PATH} is missing too. "
                "Get the dataset from kaggle.com/datasets/kartik2112/fraud-detection"
            )
        print("extracting fraudTrain.csv from kartik.zip ...")
        with zipfile.ZipFile(ZIP_PATH) as z:
            z.extract("fraudTrain.csv", "data")

    df = pd.read_csv(TRAIN_CSV)
    df["trans_date_trans_time"] = pd.to_datetime(df["trans_date_trans_time"], errors="coerce")
    df = df.dropna(subset=["trans_date_trans_time"]).sort_values("trans_date_trans_time")
    df = df.reset_index(drop=True)
    print(f"fraudTrain.csv: {len(df):,} rows, fraud {df['is_fraud'].mean():.4%}")
    if rows and rows < len(df):
        df = df.sample(n=rows, random_state=SEED).sort_values("trans_date_trans_time").reset_index(drop=True)
        print(f"sampled {len(df):,} rows, fraud {df['is_fraud'].mean():.4%}")
    return df


def to_api_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Dataset columns -> the field names of the /predict payload."""
    ts = df["trans_date_trans_time"]
    dob = pd.to_datetime(df["dob"], errors="coerce")
    age = ((ts - dob).dt.days / 365.25).fillna(40).astype(int)
    return pd.DataFrame(
        {
            "location": df["state"],
            "amount": df["amt"],
            "customer_lat": df["lat"],
            "customer_long": df["long"],
            "merchant_lat": df["merch_lat"],
            "merchant_long": df["merch_long"],
            "customer_city_population": df["city_pop"],
            "age": age,
            "customer_gender": df["gender"],
            "customer_job": df["job"],
            "customer_place_name": df["city"],
            "customer_zip_code": df["zip"].astype(str),
            "merchant_name": df["merchant"],
            "transaction_category": df["category"],
            "hour_of_day": ts.dt.hour,
            "day_of_week": ts.dt.weekday,
        },
        index=df.index,
    )


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline([
                ("imputer", SimpleImputer(strategy="mean")),
                ("scaler", StandardScaler()),
            ]), NUMERIC_COLUMNS),
            ("cat", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=MIN_CATEGORY_FREQUENCY,
                )),
            ]), CATEGORICAL_COLUMNS),
        ]
    )


def build_model() -> VotingClassifier:
    return VotingClassifier(
        estimators=[
            ("logistic_regression", LogisticRegression(solver="liblinear", random_state=SEED)),
            ("random_forest", RandomForestClassifier(random_state=SEED, n_jobs=-1)),
            ("gradient_boosting", GradientBoostingClassifier(random_state=SEED)),
        ],
        voting="soft",
        weights=[0.3, 0.3, 0.4],
    )


def cost_table(p: np.ndarray, y: np.ndarray, amounts: np.ndarray):
    """Expected cost per threshold, on real prevalence (no reweighting)."""
    mean_fraud_amount = float(amounts[y == 1].mean()) if (y == 1).any() else 0.0
    rows = []
    for thr in THRESHOLD_GRID:
        flag = p >= thr
        tp = int((flag & (y == 1)).sum())
        fp = int((flag & (y == 0)).sum())
        fn = int((~flag & (y == 1)).sum())
        reviews = tp + fp
        precision = tp / reviews if reviews else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        cost = fn * mean_fraud_amount + fp * REVIEW_COST_USD
        rows.append({
            "threshold": float(thr),
            "reviews": reviews,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "missed_fraud": fn,
            "cost_usd": round(float(cost), 2),
        })
    return rows, mean_fraud_amount


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=0,
                        help="how many rows to sample, 0 means all of fraudTrain")
    parser.add_argument("--out", default="models/candidate")
    args = parser.parse_args()

    t0 = time.time()
    df = load_training_frame(args.rows)

    # ---- time based split: validation is always NEWER than train ----
    cut = int(len(df) * (1 - VAL_FRACTION))
    train_df = df.iloc[:cut].reset_index(drop=True)
    val_df = df.iloc[cut:].reset_index(drop=True)
    print(
        f"train  : {len(train_df):>9,} rows  "
        f"{train_df.trans_date_trans_time.min()} .. {train_df.trans_date_trans_time.max()}  "
        f"fraud {train_df.is_fraud.mean():.4%}"
    )
    print(
        f"valid  : {len(val_df):>9,} rows  "
        f"{val_df.trans_date_trans_time.min()} .. {val_df.trans_date_trans_time.max()}  "
        f"fraud {val_df.is_fraud.mean():.4%}"
    )

    print("building features ...")
    X_train = build_features_frame(to_api_frame(train_df))
    X_val = build_features_frame(to_api_frame(val_df))
    y_train = train_df["is_fraud"].to_numpy()
    y_val = val_df["is_fraud"].to_numpy()

    preprocessor = build_preprocessor()
    X_train_t = preprocessor.fit_transform(X_train)
    X_val_t = preprocessor.transform(X_val)
    print(f"design matrix: {X_train_t.shape[1]} columns after one-hot")

    # same balancing the notebook used: undersample first, then oversample.
    # Fitted on train only - validation is never resampled, it keeps real prevalence.
    balancer = ImbPipeline([
        ("undersampler", RandomUnderSampler(random_state=SEED)),
        ("oversampler", SMOTE(random_state=SEED)),
    ])
    X_balanced, y_balanced = balancer.fit_resample(X_train_t, y_train)
    print(f"train rows {len(y_train):,} -> balanced {len(y_balanced):,}")

    model = build_model()
    model.fit(X_balanced, y_balanced)
    print(f"fit done in {time.time() - t0:.0f}s")

    # ---- validation decides everything that is a decision ----
    p_val = model.predict_proba(X_val_t)[:, 1]
    calibrator = IsotonicRegression(out_of_bounds="clip").fit(p_val, y_val)

    table, mean_fraud_amount = cost_table(p_val, y_val, val_df["amt"].to_numpy())
    best = min(table, key=lambda r: r["cost_usd"])
    review_threshold = best["threshold"]
    blockable = [r for r in table if r["precision"] >= BLOCK_MIN_PRECISION and r["reviews"] >= 20]
    block_threshold = blockable[0]["threshold"] if blockable else 0.95
    print(f"validation: review >= {review_threshold:.2f} (cost minimum), "
          f"block >= {block_threshold:.2f} (precision >= {BLOCK_MIN_PRECISION:.0%})")

    metrics = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "script": "scripts/train.py",
        "seed": SEED,
        "features": FEATURE_COLUMNS,
        "split": "time",
        "rows_used": int(len(df)),
        "train_rows": int(len(train_df)),
        "train_from": str(train_df.trans_date_trans_time.min()),
        "train_to": str(train_df.trans_date_trans_time.max()),
        "valid_rows": int(len(val_df)),
        "valid_from": str(val_df.trans_date_trans_time.min()),
        "valid_to": str(val_df.trans_date_trans_time.max()),
        "train_fraud_rate": round(float(y_train.mean()), 6),
        "valid_fraud_rate": round(float(y_val.mean()), 6),
        "validation": {
            "auc_roc": round(float(roc_auc_score(y_val, p_val)), 4),
            "pr_auc": round(float(average_precision_score(y_val, p_val)), 4),
            "pr_auc_baseline": round(float(y_val.mean()), 4),
            "brier_raw": round(float(((p_val - y_val) ** 2).mean()), 6),
            "brier_calibrated": round(
                float(((np.clip(calibrator.predict(p_val), 0, 1) - y_val) ** 2).mean()), 6
            ),
        },
        "thresholds": {
            "review": review_threshold,
            "block": block_threshold,
            "chosen_on": "validation (newest 15% of fraudTrain)",
            "basis": "review = cost minimum; block = lowest threshold with precision >= "
                     f"{int(BLOCK_MIN_PRECISION * 100)}%",
            "review_cost_usd": REVIEW_COST_USD,
            "mean_fraud_amount_usd": round(mean_fraud_amount, 2),
        },
        "validation_cost_table": table,
    }

    os.makedirs(args.out, exist_ok=True)
    joblib.dump(preprocessor, os.path.join(args.out, "preprocessor.joblib"))
    joblib.dump(model, os.path.join(args.out, "ensemble.joblib"))
    joblib.dump(calibrator, os.path.join(args.out, "calibrator.joblib"))
    with open(os.path.join(args.out, "thresholds.json"), "w", encoding="utf-8") as f:
        json.dump(metrics["thresholds"], f, indent=2)
    with open(os.path.join(args.out, "train_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps(metrics["validation"], indent=2))
    print(f"\nartifacts written to {args.out}/ (the live model in models/ is untouched)")
    print("next: python scripts/eval_model.py --model-dir {0}".format(args.out))


if __name__ == "__main__":
    main()
