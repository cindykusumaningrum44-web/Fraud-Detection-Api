"""Data contract for the raw CSVs.

Skipped on CI and anywhere the 346 MB datasets are missing; they are gitignored.
"""

import os

import pandas as pd
import pytest

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN = os.path.join(BASE_DIR, "data", "fraudTrain.csv")
TEST = os.path.join(BASE_DIR, "data", "fraudTest.csv")

pytestmark = pytest.mark.skipif(not os.path.exists(TRAIN), reason="dataset not present")

REQUIRED = (
    "trans_date_trans_time",
    "amt",
    "category",
    "gender",
    "state",
    "city_pop",
    "job",
    "merch_lat",
    "merch_long",
    "is_fraud",
)


def test_required_columns_exist():
    df = pd.read_csv(TRAIN, nrows=1000)
    missing = [c for c in REQUIRED if c not in df.columns]
    assert not missing, f"missing columns: {missing}"


def test_label_is_binary_and_amount_positive():
    df = pd.read_csv(TRAIN, nrows=1000)
    assert set(df["is_fraud"].unique()) <= {0, 1}
    assert (df["amt"] > 0).all()


def test_timestamps_parse():
    df = pd.read_csv(TRAIN, usecols=["trans_date_trans_time"], nrows=1000)
    assert pd.to_datetime(df["trans_date_trans_time"], errors="coerce").notna().all()


def test_no_unseen_category_in_test_file():
    if not os.path.exists(TEST):
        pytest.skip("fraudTest.csv not present")
    train = set(pd.read_csv(TRAIN, usecols=["category"], nrows=50_000)["category"])
    test = set(pd.read_csv(TEST, usecols=["category"], nrows=50_000)["category"])
    assert test <= train, f"unseen categories: {sorted(test - train)}"
