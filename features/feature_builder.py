"""
Build the feature row the model is scored on.

Data rule for this file (Tahap 1): **every feature has to be knowable at the
moment the transaction is authorised.** So:

- Nothing is computed from the label (`is_fraud`). The old
  `fraud_rate_by_location` was `groupby(location)['is_fraud'].mean()`, i.e. the
  answer was in the input.
- Nothing is computed from other rows. The old
  `customer_no_transactions` / `avg_amount_per_transaction` were card level
  aggregates over the whole dataset, so a test row contributed to its own
  feature. Group means over the frame are gone too
  (`mean_amount_by_location`, `amount_deviation_from_location_mean`).
- No field that the API can never see. `customer_no_orders`,
  `customer_no_payments`, `transaction_type` and `merchant_id` never existed in
  the dataset, so they were always NaN and always filled by the imputer.

What is left is the transaction itself, its merchant, the customer's static
profile and the time it happened. Historical behaviour (e.g. "how many times
did this card transact in the last hour") is a feature worth having, but it
needs a feature store that does not exist yet - see MODEL_CARD, limitations.

The training script (`scripts/train.py`) and the API call the same pair of
functions here: `build_features` for one request dict, `build_features_frame`
for a whole training frame. A test asserts the two agree row for row.
"""

import math
import os
from datetime import datetime
from typing import Any, Dict

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PREPROCESSOR_PATH = os.path.join(BASE_DIR, "models", "preprocessor.joblib")

# COLUMN ORDER FROM TRAINING, THE ORDER IS NOT OPTIONAL
FEATURE_COLUMNS = [
    "location",
    "amount",
    "customer_lat",
    "customer_long",
    "merchant_lat",
    "merchant_long",
    "distance_customer_merchant",
    "customer_city_population",
    "age",
    "customer_gender",
    "customer_job",
    "customer_place_name",
    "customer_zip_code",
    "merchant_name",
    "transaction_category",
    "hour_of_day",
    "day_of_week",
    "amount_per_city_pop",
]

CATEGORICAL_COLUMNS = [
    "location",
    "customer_gender",
    "customer_job",
    "customer_place_name",
    "customer_zip_code",
    "merchant_name",
    "transaction_category",
]

NUMERIC_COLUMNS = [c for c in FEATURE_COLUMNS if c not in CATEGORICAL_COLUMNS]


def _num(value: Any, default: float = 0.0) -> float:
    """Read a number from any input shape; None / '' / NaN falls back to default."""
    if value is None:
        return default
    if isinstance(value, str):
        if not value.strip():
            return default
        value = value.strip()
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(value) or math.isinf(value):
        return default
    return value


def _num_opt(value: Any) -> float:
    """A number, or NaN when the field was not sent (which means unknown)."""
    if value is None:
        return float("nan")
    if isinstance(value, str) and not value.strip():
        return float("nan")
    return _num(value, float("nan"))


# Full state name <-> abbreviation. The model is trained on FULL NAMES, so a raw
# "NY" has to be expanded or OneHotEncoder (handle_unknown='ignore') zeroes every
# categorical feature and the prediction comes out the same for any input.
_ABBREV_TO_STATE = {
    "AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas",
    "CA": "California", "CO": "Colorado", "CT": "Connecticut",
    "DE": "Delaware", "DC": "District of Columbia", "FL": "Florida",
    "GA": "Georgia", "HI": "Hawaii", "ID": "Idaho", "IL": "Illinois",
    "IN": "Indiana", "IA": "Iowa", "KS": "Kansas", "KY": "Kentucky",
    "LA": "Louisiana", "ME": "Maine", "MD": "Maryland",
    "MA": "Massachusetts", "MI": "Michigan", "MN": "Minnesota",
    "MS": "Mississippi", "MO": "Missouri", "MT": "Montana",
    "NE": "Nebraska", "NV": "Nevada", "NH": "New Hampshire",
    "NJ": "New Jersey", "NM": "New Mexico", "NY": "New York",
    "NC": "North Carolina", "ND": "North Dakota", "OH": "Ohio",
    "OK": "Oklahoma", "OR": "Oregon", "PA": "Pennsylvania",
    "RI": "Rhode Island", "SC": "South Carolina", "SD": "South Dakota",
    "TN": "Tennessee", "TX": "Texas", "UT": "Utah", "VT": "Vermont",
    "VA": "Virginia", "WA": "Washington", "WV": "West Virginia",
    "WI": "Wisconsin", "WY": "Wyoming", "AS": "American Samoa",
    "GU": "Guam", "MP": "Northern Mariana Islands", "PR": "Puerto Rico",
    "UM": "United States Minor Outlying Islands", "VI": "Virgin Islands, U.S.",
}
_STATE_BY_LOWER = {v.lower(): v for v in _ABBREV_TO_STATE.values()}


def _location(value: Any) -> str:
    """Normalise one location to the training format: the full state name."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return "nan"  # numeric ids have no counterpart in the training data
    if value is None:
        return "nan"
    text = str(value).strip()
    if not text:
        return "nan"
    abbrev = text.upper()
    if abbrev in _ABBREV_TO_STATE:
        return _ABBREV_TO_STATE[abbrev]
    return _STATE_BY_LOWER.get(text.lower(), text)


def _cat(value: Any) -> str:
    """Category to string, empty becomes 'nan'.

    Training ran `astype(str)` on the categorical columns, so NaN there became
    the string 'nan' and 'nan' is a real OneHotEncoder category. Sending
    np.nan from here would mismatch every categorical feature and zero them
    all out.
    """
    if value is None:
        return "nan"
    if isinstance(value, float) and math.isnan(value):
        return "nan"
    text = str(value).strip()
    return text if text else "nan"


def haversine_km(lat1, lon1, lat2, lon2):
    """Great circle distance in km. Works on scalars and on numpy arrays."""
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = p2 - p1
    dl = np.radians(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def build_features(input_data: Dict[str, Any]) -> pd.DataFrame:
    """
    Build one row with the 18 features in training order.

    Features that were sent are used as they are. The derived ones (distance,
    amount_per_city_pop) are computed here from this row only. Anything missing
    gets NaN, which the imputer inside the preprocessor fills with the training
    mean; hour_of_day and day_of_week fall back to the current time.
    """
    now = datetime.now()
    row = dict(input_data)
    if row.get("hour_of_day") in (None, ""):
        row["hour_of_day"] = now.hour
    if row.get("day_of_week") in (None, ""):
        row["day_of_week"] = now.weekday()
    return build_features_frame(pd.DataFrame([row]))


def build_features_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Vectorised build for a whole frame of API shaped columns.

    `df` is expected to carry the field names of the /predict payload
    (amount, location, customer_lat, ...). Missing columns are treated as NaN.
    """
    def col(name: str) -> pd.Series:
        if name in df.columns:
            return df[name]
        return pd.Series([np.nan] * len(df), index=df.index)

    amount = pd.to_numeric(col("amount"), errors="coerce")
    customer_lat = pd.to_numeric(col("customer_lat"), errors="coerce")
    customer_long = pd.to_numeric(col("customer_long"), errors="coerce")
    merchant_lat = pd.to_numeric(col("merchant_lat"), errors="coerce")
    merchant_long = pd.to_numeric(col("merchant_long"), errors="coerce")
    city_pop = pd.to_numeric(col("customer_city_population"), errors="coerce")
    age = pd.to_numeric(col("age"), errors="coerce")

    coords_ok = customer_lat.notna() & customer_long.notna() & merchant_lat.notna() & merchant_long.notna()
    distance = pd.Series(np.nan, index=df.index, dtype=float)
    if coords_ok.any():
        distance.loc[coords_ok] = haversine_km(
            customer_lat[coords_ok].to_numpy(),
            customer_long[coords_ok].to_numpy(),
            merchant_lat[coords_ok].to_numpy(),
            merchant_long[coords_ok].to_numpy(),
        )

    with np.errstate(divide="ignore", invalid="ignore"):
        per_city_pop = amount / city_pop

    def cat_col(name: str) -> pd.Series:
        s = col(name).astype("string").str.strip()
        return s.fillna("nan").replace("", "nan").astype(str)

    loc = col("location")
    location = loc.map(_location) if len(df) else pd.Series([], dtype=str)

    out = pd.DataFrame(
        {
            "location": location,
            "amount": amount,
            "customer_lat": customer_lat,
            "customer_long": customer_long,
            "merchant_lat": merchant_lat,
            "merchant_long": merchant_long,
            "distance_customer_merchant": distance,
            "customer_city_population": city_pop,
            "age": age,
            "customer_gender": cat_col("customer_gender"),
            "customer_job": cat_col("customer_job"),
            "customer_place_name": cat_col("customer_place_name"),
            "customer_zip_code": cat_col("customer_zip_code"),
            "merchant_name": cat_col("merchant_name"),
            "transaction_category": cat_col("transaction_category"),
            "hour_of_day": pd.to_numeric(col("hour_of_day"), errors="coerce"),
            "day_of_week": pd.to_numeric(col("day_of_week"), errors="coerce"),
            "amount_per_city_pop": per_city_pop,
        },
        index=df.index,
    )

    return out[FEATURE_COLUMNS]
