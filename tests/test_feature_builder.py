import math

import pandas as pd
import pytest

from features.feature_builder import (
    FEATURE_COLUMNS,
    build_features,
    build_features_frame,
)

# fields that were removed in Tahap 1 because they leaked the label or the frame
FORBIDDEN = {
    "fraud_rate_by_location",
    "mean_amount_by_location",
    "amount_deviation_from_location_mean",
    "customer_no_transactions",
    "avg_amount_per_transaction",
}


def test_returns_all_columns_in_training_order():
    df = build_features({"location": "NY", "amount": 250})
    assert list(df.columns) == FEATURE_COLUMNS
    assert len(FEATURE_COLUMNS) == 18


def test_no_leaky_feature_is_left():
    assert not FORBIDDEN & set(FEATURE_COLUMNS)


def test_state_abbreviation_is_expanded():
    df = build_features({"location": "NY", "amount": 250})
    assert df["location"].iloc[0] == "New York"


def test_missing_fields_stay_nan():
    df = build_features({"location": "NY", "amount": 250})
    assert math.isnan(df["age"].iloc[0])
    assert math.isnan(df["distance_customer_merchant"].iloc[0])


def test_distance_and_ratio_are_derived_from_this_row_only():
    df = build_features(
        {
            "location": "NY",
            "amount": 100.0,
            "customer_lat": 40.0,
            "customer_long": -74.0,
            "merchant_lat": 40.0,
            "merchant_long": -73.0,
            "customer_city_population": 1000,
        }
    )
    row = df.iloc[0]
    assert row["distance_customer_merchant"] == pytest.approx(85.2, abs=0.5)
    assert row["amount_per_city_pop"] == pytest.approx(0.1)


def test_single_row_and_frame_builders_agree():
    frame = pd.DataFrame(
        [
            {
                "location": "NY",
                "amount": 250.0,
                "customer_lat": 40.0,
                "customer_long": -74.0,
                "merchant_lat": 40.5,
                "merchant_long": -73.5,
                "customer_city_population": 8000,
                "age": 41,
                "customer_gender": "F",
                "customer_job": "Engineer",
                "customer_place_name": "New York",
                "customer_zip_code": "10001",
                "merchant_name": "fraud_Test",
                "transaction_category": "grocery_pos",
                "hour_of_day": 13,
                "day_of_week": 2,
            }
        ]
    )
    single = build_features(frame.iloc[0].to_dict())
    batch = build_features_frame(frame)
    pd.testing.assert_frame_equal(single, batch, check_dtype=False)
