"""Guards against the label leaking back into the features.

Fraud stage 1 (PR #3) removed features that were derived from is_fraud
(fraud_rate_by_location and friends). These two tests make sure they cannot walk
back in unnoticed: a feature list that decides its own answer is worse than no
model at all.
"""

from features.feature_builder import FEATURE_COLUMNS

FORBIDDEN_PREFIXES = (
    "fraud_rate",
    "customer_no_",
    "transaction_type",
    "merchant_id",
)


def test_no_label_derived_features():
    bad = [
        col
        for col in FEATURE_COLUMNS
        if any(col.startswith(prefix) for prefix in FORBIDDEN_PREFIXES)
    ]
    assert not bad, f"features that leak the label or never existed: {bad}"


def test_feature_count_is_stable():
    # 29 -> 18 in tahap 1. If this number changes, MODEL_CARD.md, metrics.json and
    # the preprocessor all have to be rebuilt together.
    assert len(FEATURE_COLUMNS) == 18, (
        f"FEATURE_COLUMNS has {len(FEATURE_COLUMNS)} entries; re-run "
        "scripts/train.py + scripts/eval_model.py and update the model card"
    )
