"""Feature drift and per-outlet error monitoring for MP151."""

from __future__ import annotations

import numpy as np


def positive_predictions(model, features):
    """Loaf counts cannot be negative, so clip the model output at zero."""
    return np.maximum(model.predict(features), 0)


def population_stability_index(reference, current, bins=10):
    """PSI of ``current`` against quantile bins of ``reference``; None when either side is empty."""
    reference = reference.dropna().to_numpy()
    current = current.dropna().to_numpy()
    if not len(reference) or not len(current):
        return None

    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    interior = edges[1:-1]
    if len(edges) == 1:
        value = edges[0]
        interior = [value, np.nextafter(float(value), np.inf)]
    edges = [-np.inf, *interior, np.inf]
    ref = np.maximum(np.histogram(reference, bins=edges)[0] / len(reference), 1e-6)
    new = np.maximum(np.histogram(current, bins=edges)[0] / len(current), 1e-6)
    return float(np.sum((new - ref) * np.log(new / ref)))


def feature_psi(reference, current, columns, bins=10):
    """PSI for every listed numeric column."""
    return {column: population_stability_index(reference[column], current[column], bins) for column in columns}


def most_drifted_feature(psi):
    """Column with the highest PSI, ignoring columns that could not be scored."""
    return max((key for key in psi if psi[key] is not None), key=psi.get, default=None)


def mae_by_group(model, frame, columns, target, group):
    """Mean absolute error of ``model`` on ``frame`` for each value of ``group``."""
    errors = frame.assign(error=np.abs(frame[target] - positive_predictions(model, frame[columns])))
    return {key: float(value) for key, value in errors.groupby(group)["error"].mean().items()}


def monitoring_summary(model, reference, current, data, bins=10):
    """Drift of ``current`` against ``reference`` and how well ``model`` serves each group on ``current``."""
    columns = data["numeric_features"] + data["categorical_features"]
    psi = feature_psi(reference, current, data["numeric_features"], bins)
    group_mae = mae_by_group(model, current, columns, data["target_column"], data["group_column"])
    return {
        "psi": psi,
        "most_drifted_feature": most_drifted_feature(psi),
        "mae_by_group": group_mae,
        "worst_served_group": max(group_mae, key=group_mae.get),
    }
