import numpy as np
import pandas as pd
import pytest

from mp151.monitoring import (
    feature_psi,
    mae_by_group,
    monitoring_summary,
    most_drifted_feature,
    positive_predictions,
)


class Fixed:
    """A stand-in model that returns preset predictions."""

    def __init__(self, values):
        self.values = np.asarray(values, dtype=float)

    def predict(self, features):
        return self.values[: len(features)]


DATA = {
    "target_column": "loaves_sold",
    "group_column": "outlet",
    "numeric_features": ["price_rs", "shelf_hours"],
    "categorical_features": ["outlet"],
}


def test_positive_predictions_never_go_below_zero():
    assert list(positive_predictions(Fixed([-5, 0, 7]), pd.DataFrame(index=range(3)))) == [0, 0, 7]


def test_feature_psi_flags_only_the_shifted_column():
    rng = np.random.default_rng(151)
    reference = pd.DataFrame({"price_rs": rng.normal(40, 5, 400), "shelf_hours": rng.normal(12, 2, 400)})
    current = reference.assign(shelf_hours=reference["shelf_hours"] + 8)
    psi = feature_psi(reference, current, ["price_rs", "shelf_hours"])
    assert psi["price_rs"] == pytest.approx(0)
    assert psi["shelf_hours"] > 0.25
    assert most_drifted_feature(psi) == "shelf_hours"


def test_most_drifted_feature_skips_unscored_columns():
    assert most_drifted_feature({"a": None, "b": 0.1}) == "b"
    assert most_drifted_feature({"a": None}) is None


def test_mae_by_group_uses_clipped_predictions():
    frame = pd.DataFrame({
        "outlet": ["Mall Road", "Mall Road", "Station Road"],
        "loaves_sold": [100, 110, 10],
        "price_rs": [40, 41, 42],
    })
    errors = mae_by_group(Fixed([90, 130, -20]), frame, ["price_rs"], "loaves_sold", "outlet")
    assert errors == {"Mall Road": pytest.approx(15), "Station Road": pytest.approx(10)}


def test_monitoring_summary_names_drift_and_worst_outlet():
    reference = pd.DataFrame({
        "price_rs": np.linspace(30, 50, 60), "shelf_hours": np.linspace(8, 14, 60),
        "outlet": ["Mall Road", "Station Road"] * 30, "loaves_sold": 200.0,
    })
    current = reference.assign(shelf_hours=reference["shelf_hours"] + 10)
    predictions = np.where(current["outlet"] == "Station Road", 260, 205)
    summary = monitoring_summary(Fixed(predictions), reference, current, DATA)
    assert summary["most_drifted_feature"] == "shelf_hours"
    assert summary["worst_served_group"] == "Station Road"
    assert summary["mae_by_group"]["Station Road"] == pytest.approx(60)
    assert set(summary["psi"]) == {"price_rs", "shelf_hours"}
