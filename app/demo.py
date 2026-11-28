"""An opt-in forecast model trained solely on deterministic simulated data."""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from mp151.features import build_preprocessor


def build_demo_model(params):
    rng = np.random.default_rng(151)
    size = 450
    rows = pd.DataFrame({
        "price_rs": rng.uniform(20, 75, size),
        "temp_c": rng.uniform(9, 43, size),
        "footfall_index": rng.uniform(10, 100, size),
        "competitor_shops": rng.integers(0, 8, size),
        "shelf_hours": rng.uniform(5, 24, size),
        "orders_previous_day": rng.integers(0, 500, size),
        "day_type": rng.choice(["weekday", "weekend", "festival"], size),
        "outlet": rng.choice(["Station Road", "Mall Road", "College Gate"], size),
    })
    targets = (
        100 + 2.4 * rows.footfall_index + 0.32 * rows.orders_previous_day
        - 1.1 * rows.price_rs - 1.3 * rows.temp_c - 5 * rows.competitor_shops
        + 2 * rows.shelf_hours
        + rows.day_type.map({"weekday": 0, "weekend": 24, "festival": 56})
        + rows.outlet.map({"Station Road": 32, "Mall Road": 15, "College Gate": 0})
        + rng.normal(0, 12, size)
    )
    model = Pipeline([("features", build_preprocessor(params)), ("regression", Ridge())])
    return model.fit(rows, targets.clip(lower=0))
