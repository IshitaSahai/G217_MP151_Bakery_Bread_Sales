import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from mp151.retrain import chronological_split, retrain_and_compare, should_promote


def sales(start, days, slope):
    """Daily rows where loaves sold follow footfall with a period-specific slope."""
    footfall = np.tile(np.arange(10, 60, 5), days // 10 + 1)[:days].astype(float)
    return pd.DataFrame({
        "date": pd.date_range(start, periods=days).strftime("%Y-%m-%d"),
        "footfall_index": footfall,
        "loaves_sold": slope * footfall,
    })


@pytest.mark.parametrize(("baseline", "retrained", "expected"), [(100, 92, True), (100, 93, False), (50, 20, True)])
def test_promotion_requires_the_configured_margin(baseline, retrained, expected):
    assert should_promote(baseline, retrained, 0.92) is expected


def test_retraining_on_shifted_data_is_promoted():
    train = sales("2026-01-01", 60, slope=2.0)
    later = sales("2026-03-02", 40, slope=4.0).sample(frac=1, random_state=151)
    baseline = LinearRegression().fit(train[["footfall_index"]], train["loaves_sold"])
    result = retrain_and_compare(baseline, train, later, ["footfall_index"], "loaves_sold", "date", 0.7, 0.92)
    assert len(result.expanded) == 60 + 28
    assert result.expanded["date"].iloc[60:].is_monotonic_increasing
    assert result.retrained_mae < result.baseline_mae
    assert result.promote and result.decision == "promote"
    assert result.retrained is not baseline


def test_unchanged_data_keeps_the_baseline():
    train = sales("2026-01-01", 60, slope=2.0)
    later = sales("2026-03-02", 40, slope=2.0)
    later["loaves_sold"] += np.resize([6.0, -6.0, 3.0, -3.0], len(later))
    baseline = LinearRegression().fit(train[["footfall_index"]], train["loaves_sold"])
    result = retrain_and_compare(baseline, train, later, ["footfall_index"], "loaves_sold", "date", 0.7, 0.92)
    assert result.decision == "keep"


def test_split_needs_rows_on_both_sides():
    with pytest.raises(ValueError):
        chronological_split(pd.DataFrame({"date": ["2026-01-01"]}), 0.5, "date")
