import pandas as pd

from scripts.drift_report import psi_from_proportions, compare


def test_identical_distributions_have_zero_psi():
    dist = {"a": 0.5, "b": 0.5}
    assert psi_from_proportions(dist, dist) == 0.0


def test_shifted_distribution_is_flagged():
    expected = {"a": 0.8, "b": 0.2}
    actual = {"a": 0.2, "b": 0.8}
    assert psi_from_proportions(expected, actual) > 0.2


def test_compare_returns_columns_sorted_by_drift():
    reference = {
        "categorical": {
            "category": {"a": 0.5, "b": 0.5},
            "gender": {"M": 0.5, "F": 0.5},
        }
    }
    df = pd.DataFrame(
        {
            "category": ["a"] * 90 + ["b"] * 10,  # shifted
            "gender": ["M"] * 50 + ["F"] * 50,  # unchanged
        }
    )

    rows = compare(df, reference)

    assert rows[0][0] == "category"
    assert rows[0][1] > 0.2
    assert rows[1][0] == "gender"
    assert rows[1][1] < 0.1
