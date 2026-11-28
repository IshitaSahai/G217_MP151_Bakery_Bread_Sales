import pandas as pd
import pytest

from mp151.cleaning import clean_bakery_dataframe
from mp151.config import load_params
from mp151.train import chronological_split, population_stability_index


def test_cleaning_preserves_raw_and_repairs_values():
    raw = pd.DataFrame({
        "outlet": ["Mall Road"], "price_rs": [3325], "orders_previous_day": [9999],
        "loaves_sold": [2001], "day_type": [" WKND "],
    })
    clean = clean_bakery_dataframe(raw, load_params())
    assert raw["price_rs"].iloc[0] == 3325
    assert clean["price_rs"].iloc[0] == pytest.approx(33.25)
    assert clean["loaves_sold"].iloc[0] == pytest.approx(200.1)
    assert clean["day_type"].iloc[0] == "weekend"
    assert pd.isna(clean["orders_previous_day"].iloc[0])


def test_stability_index_detects_shift_from_constant_and_variable_inputs():
    constant = pd.Series([10, 10, 10])
    variable = pd.Series(range(50))
    for reference in (constant, variable):
        assert population_stability_index(reference, reference) == pytest.approx(0)
        assert population_stability_index(reference, reference + 50) > 0.25
    assert population_stability_index(constant, pd.Series([None])) is None


def test_chronological_split_never_shuffles_dates():
    frame = pd.DataFrame({"date": ["2026-01-03", "2026-01-01", "2026-01-02"]})
    earlier, later = chronological_split(frame, 0.67, "date")
    assert list(earlier["date"]) == ["2026-01-01", "2026-01-02"]
    assert list(later["date"]) == ["2026-01-03"]
