"""Score the original holdout rows with the current champion."""

from urllib.parse import urlsplit

import joblib
import numpy as np
import pandas as pd

from mp151.cleaning import clean_bakery_dataframe
from mp151.config import load_params, resolve_path


def load_champion(params):
    database = resolve_path("mlflow.db")
    if not database.is_file():
        return joblib.load(resolve_path(params["paths"]["model"]))["model"]

    from mlflow import MlflowClient
    from mlflow.sklearn import load_model

    client = MlflowClient(tracking_uri=f"sqlite:///{database.as_posix()}")
    name = params["training"]["registered_model"]
    champion = client.get_model_version_by_alias(name, "champion")
    location = client.get_model_version_download_uri(name, champion.version)
    if not urlsplit(location).scheme:
        location = str(resolve_path(location))
    return load_model(location)


def score_holdout(params):
    paths = params["paths"]
    data = params["data"]
    raw = pd.read_csv(resolve_path(paths["raw_holdout"]))
    id_column = data["id_column"]
    if raw[id_column].isna().any() or not raw[id_column].is_unique:
        raise ValueError("Each holdout row must have a unique, nonempty record ID.")
    model = load_champion(params)
    clean = clean_bakery_dataframe(raw, params, is_training=False)
    columns = data["numeric_features"] + data["categorical_features"]
    values = np.maximum(model.predict(clean[columns]), 0)
    predictions = pd.Series(np.round(values, 2), index=clean[id_column])
    output = raw[[id_column]].assign(prediction=raw[id_column].map(predictions))
    if not np.isfinite(output["prediction"]).all():
        raise ValueError("Each holdout record must have a finite prediction.")
    destination = resolve_path(paths["holdout_predictions"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(destination, index=False)
    return destination


if __name__ == "__main__":
    print(score_holdout(load_params()))
