# Model Card — Fraud Detection Ensemble

## What it is

A `VotingClassifier` that scores card transactions. Three models vote, with fixed
weights:

| Member | Weight |
|---|---|
| LogisticRegression | 0.3 |
| RandomForestClassifier | 0.3 |
| GradientBoostingClassifier | 0.4 |

The output is one number between 0 and 1. `features/inference.py` turns it into a
decision using two thresholds (see below). Nothing in this model is time aware:
it is a static artifact, retrained by hand.

## Training data

`data/fraudTrain.csv` only (`kartik2112/fraud-detection`). `data/fraudTest.csv`
is the holdout and is **never** opened by training.

The split is by **time**, not at random, because fraud behaviour moves with time:
a random split lets the model learn from transactions that happen later.

| Window | Rows | Time | Fraud |
|---|---|---|---|
| train | 1,102,173 | 2019-01-01 00:00:18 .. 2020-04-03 17:53:52 | 0.578% |
| validation | 194,502 | 2020-04-03 17:54:44 .. 2020-06-21 12:13:37 | 0.583% |
| test (untouched) | 555,719 | 2020-06-21 12:14:25 .. 2020-12-31 23:59:34 | 0.386% |

Validation is the newest 15% of `fraudTrain.csv`. It is what chooses the
calibrator and the two thresholds. The test file only reports them.

The classes are balanced with RUS + SMOTE, fitted on the training window only.

## Features (18, all available at authorisation time)

`location`, `amount`, `customer_lat`, `customer_long`, `merchant_lat`,
`merchant_long`, `distance_customer_merchant` (derived), `customer_city_population`,
`age` (from date of birth and transaction time), `customer_gender`, `customer_job`,
`customer_place_name`, `customer_zip_code`, `merchant_name`,
`transaction_category`, `hour_of_day`, `day_of_week`, `amount_per_city_pop`
(derived).

`features/feature_builder.py` is the only place that builds them, and
`scripts/train.py` and the API call the same two functions there, so the training
input and the serving input cannot drift apart. A test asserts a one-row build and
a frame build agree.

### What Tahap 1 removed, and why

| Feature | Why it is gone |
|---|---|
| `fraud_rate_by_location` | it was `groupby(location)['is_fraud'].mean()` over the whole frame before the split — the label was in the input |
| `customer_no_transactions`, `avg_amount_per_transaction` | per-card aggregates over the whole frame, so a test row contributed to its own feature |
| `mean_amount_by_location` | mean over the whole frame, computed before the split |
| `amount_deviation_from_location_mean` | derived from the two aggregates above |
| `customer_no_orders`, `customer_no_payments`, `transaction_type`, `merchant_id` | never existed in the dataset; always NaN, always imputed |

The old card reported AUC 0.9963 / PR-AUC 0.9753. Both came from the leaky
feature set, and the PR-AUC was measured on a 25,000 row sample whose fraud rate
was 8.58% (22× the real 0.386%).

## Files

| File | Size | Role |
|---|---|---|
| `ensemble.joblib` | 32 MB | the model, this is the one loaded |
| `preprocessor.joblib` | 73 KB | ColumnTransformer (imputer, scaler, one-hot with rare categories pooled) |
| `calibrator.joblib` | 2 KB | isotonic regression fitted on the validation window |
| `thresholds.json` | — | review / block threshold chosen on validation |
| `metrics.json` | — | test numbers, produced by `scripts/eval_model.py` |
| `legacy/` | — | the pre-Tahap-1 artifacts, kept only as a record, not loaded |

Pinned versions matter: scikit-learn 1.6.1, numpy 2.2.6, scipy 1.15.3, joblib 1.5.3.
A different scikit-learn raises `InconsistentVersionWarning` and can fail to
unpickle.

## Metrics

Test file, all 555,719 rows, real prevalence 0.386%, no reweighting
(`models/metrics.json`):

| Metric | Validation (picks thresholds) | Test (reports only) |
|---|---|---|
| AUC-ROC | 0.9826 | 0.9770 |
| PR-AUC | 0.5021 | 0.4134 |
| PR-AUC baseline (fraud rate) | 0.0058 | 0.0039 |
| Brier, raw | 0.036322 | 0.036276 |
| Brier, calibrated | 0.003761 | 0.002869 |

PR-AUC is the honest number to watch here: with 0.386% positives, a random
ranking scores 0.0039. The test PR-AUC is lower than validation because the test
window is 6 months further into the future.

### Calibration

Why it is needed: with classes balanced 50/50 during training the raw score reads
far too high. The isotonic calibrator is fitted on the validation window.

| Calibrated bucket | Rows | Predicted mean | Actual (test) |
|---|---|---|---|
| 0.00–0.05 | 543,122 | 0.0007 | 0.0006 |
| 0.05–0.20 | 8,863 | 0.0843 | 0.0582 |
| 0.20–0.40 | 1,980 | 0.3514 | 0.2495 |
| 0.40–0.60 | 1,196 | 0.4373 | 0.3579 |
| 0.60–0.80 | 374 | 0.6980 | 0.6123 |
| 0.80–1.01 | 184 | 0.8765 | 0.8207 |

The test file is out of time for the calibrator too, which is why the middle
buckets read a little high: drift, not a fitting bug.

## Thresholds and business cost

Cost assumptions: a manual review costs USD 1.56, the amount field is already
USD, average fraud amount USD 528.36 (test file). No model at all: all 2,145
frauds pass, about **$1.13 M**.

Thresholds chosen on the validation window:

- **review = 0.40**: the cost minimum on validation.
- **block = 0.95**: the lowest threshold whose precision reaches 90% (auto-block
  without a human, so it has to be right).

On the test file:

| Threshold | Reviews | Precision | Recall | Fraud missed | Total cost |
|---|---|---|---|---|---|
| 0.35 | 36,417 | 5.6% | 94.7% | 114 | $113,875 |
| **0.40 (review)** | 25,665 | 7.8% | 93.6% | 138 | **$109,820** |
| 0.60 | 8,454 | 19.4% | 76.5% | 505 | $277,450 |
| 0.75 | 3,928 | 34.0% | 62.2% | 811 | $432,544 |
| 0.95 (block) | 539 | 69.0% | 17.3% | 1,773 | $937,037 |

Decision split at the chosen thresholds on the test file:

| Decision | Transactions | Fraud inside | Fraud rate in group |
|---|---|---|---|
| BLOCK | 539 | 372 | 69.0% |
| REVIEW | 25,126 | 1,635 | 6.5% |
| ALLOW | 530,054 | 138 | 0.03% |

The review queue is 25,126 transactions (4.5% of all volume) for 6.5% precision —
that is what a cost minimum looks like when a review is cheap and fraud is
expensive. Raise `FRAUD_REVIEW_THRESHOLD` if the analyst queue is the binding
constraint; the table above is the trade.

Both thresholds are env vars, `FRAUD_REVIEW_THRESHOLD` and `FRAUD_BLOCK_THRESHOLD`,
defaulting to `models/thresholds.json`.

## How the decision is made

```
fraud_probability >= 0.95  -> BLOCK
fraud_probability >= 0.40  -> REVIEW
otherwise                  -> ALLOW
```

The thresholds are applied to the **raw** score, not the calibrated one. The
calibrated number is returned in the response as `calibrated_probability` and shown
in the UI, but it does not influence the decision.

## Limitations

- **No behavioural history.** Everything about "how this card usually behaves"
  (velocity, previous amount, time since last transaction) is gone with the leak.
  Serving those needs a feature store built from past transactions only; until
  then the model only sees the transaction itself. That caps PR-AUC around 0.4.
- **Sample size after balancing.** RUS + SMOTE leaves 12,746 training rows out of
  1.1 M. Tahap 2 compares this against no resampling and against class weights.
- Static artifact. Drift since the training data was collected is not measured.
- Test is one fixed future window (2020-06 .. 2020-12). It says nothing about
  2021 or later.
- Explanations (`top_factors`) are a first order approximation, importance times
  deviation; they are not SHAP and not causal.
- No fairness analysis by gender, age or location has been done.
- The model was trained on public data, not on real transactions from a business.
  It is a portfolio artifact, not something to put in front of real customers
  without retraining on their own data.

## Reproduce the numbers

```bash
python scripts/train.py --out models/candidate     # time split, writes calibrator + thresholds
python scripts/eval_model.py --model-dir models    # scores the whole fraudTest.csv, writes metrics.json
python scripts/make_report.py                      # rewrites artifacts/reports/model-evaluation.html
```

Requires `data/fraudTrain.csv` and `data/fraudTest.csv` (not in the repo, from the
Kaggle dataset `kartik2112/fraud-detection`).

## Fairness

Measured on `fraudTest.csv` at the block threshold 0.95 (`scripts/fairness_report.py`,
report in `artifacts/reports/fairness.html`). TPR = share of real fraud that gets
blocked without a human in the loop.

| Group | Rows | Fraud | TPR | Block rate |
|---|---|---|---|---|
| M | 250,833 | 981 | 0.241 | 0.001 |
| F | 304,886 | 1,164 | 0.117 | 0.001 |
| under 30 | 94,017 | 317 | 0.136 | 0.001 |
| 30-39 | 127,682 | 471 | 0.115 | 0.001 |
| 40-49 | 129,098 | 378 | 0.077 | 0.001 |
| 50-59 | 81,867 | 404 | 0.295 | 0.002 |
| 60+ | 123,055 | 575 | 0.221 | 0.001 |

TPR gap: 0.124 between genders, 0.218 between age bands — both above the 0.10 line.
BLOCK runs without a human, so a lower TPR for women and for the 30-49 band means
the model misses more of their fraud at that threshold. The mitigation is not a
per-group threshold (that would be a different decision rule for the same
transaction); it is to keep the block threshold high enough that BLOCK only fires
where precision is above 90%, and to route the rest to REVIEW, where a human sees
the transaction. This gap is why 93.6% of all fraud is caught at the review
threshold while only ~18% is blocked outright.

## Risk register

| Risk | Impact | Mitigation |
|---|---|---|
| Data drift | PR-AUC falls silently | `scripts/drift_report.py` (PSI, alert at 0.2) + monthly view from `scripts/monthly_performance.py` |
| A worse model gets promoted | production gets quietly worse | gate in `scripts/promote_model.py`; rollback with `scripts/rollback_model.py` |
| Labels arrive late | recall falls before anyone notices | `POST /feedback` + `scripts/late_label_sim.py` |
| Bias against a group | unfair BLOCKs | `scripts/fairness_report.py` on every release |
| Open `/predict` in production | anyone can call the API | `FRAUD_ENV=production` refuses to start without `FRAUD_API_KEY` |
| Counter split across workers | `/metrics` under-reports | one gunicorn worker with 4 threads |

## Monitoring

- `/metrics` (Prometheus text) is scraped by Prometheus (`monitoring/prometheus.yml`),
  alerts in `monitoring/alerts.yml`: API down, model not loaded, high reject rate, p95 > 250 ms
- Drift: `scripts/drift_report.py` against `models/reference_stats.json` (PSI)
- Performance per month: `scripts/monthly_performance.py`
- Model currently in production: `models/registry/index.json` → `current`,
  details in `models/active_manifest.json`

## Reproduce the checks

```bash
python scripts/register_model.py --version 2026-12-28   # registry entry + manifest
python scripts/promote_model.py --version 2026-12-28    # gate, refuses a worse model
python scripts/drift_report.py                          # PSI vs reference stats
python scripts/monthly_performance.py                   # recall / precision per month
python scripts/fairness_report.py                       # TPR per group
```
