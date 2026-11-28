"""Score the original holdout feature file with the saved champion."""

import joblib
import numpy as np
import pandas as pd

from mp151.cleaning import clean_bakery_dataframe
from mp151.config import load_params, resolve_path


def score_holdout(params):
    paths = params["paths"]
    data = params["data"]
    raw = pd.read_csv(resolve_path(paths["raw_holdout"]))
    bundle = joblib.load(resolve_path(paths["model"]))
    clean = clean_bakery_dataframe(raw, params, is_training=False)
    columns = data["numeric_features"] + data["categorical_features"]
    values = np.maximum(bundle["model"].predict(clean[columns]), 0)
    predictions = pd.Series(values, index=clean[data["id_column"]])
    output = raw[[data["id_column"]]].assign(prediction=raw[data["id_column"]].map(predictions))
    destination = resolve_path(paths["holdout_predictions"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(destination, index=False)
    return destination


if __name__ == "__main__":
    print(score_holdout(load_params()))
