"""Train a baseline, measure drift, and evaluate a retrained candidate."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures

from mp151.cleaning import clean_bakery_dataframe
from mp151.config import load_params, resolve_path
from mp151.data_quality import compute_file_sha256
from mp151.features import build_preprocessor


def build_candidates(params):
    def pipeline(*steps):
        return Pipeline([("features", build_preprocessor(params)), *steps])

    return {
        "ridge": pipeline(("regression", Ridge(alpha=1))),
        "log_ridge": pipeline(("regression", TransformedTargetRegressor(
            regressor=Ridge(alpha=1), func=np.log1p, inverse_func=np.expm1,
        ))),
        "poly2_ridge": pipeline(
            ("interactions", PolynomialFeatures(degree=2, include_bias=False)),
            ("regression", Ridge(alpha=10)),
        ),
        "random_forest": pipeline(("regression", RandomForestRegressor(
            n_estimators=120, min_samples_leaf=5, random_state=params["training"]["seed"],
        ))),
    }


def positive_predictions(model, features):
    return np.maximum(model.predict(features), 0)


def population_stability_index(reference, current, bins=10):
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


def chronological_split(frame, fraction, date_column):
    ordered = frame.sort_values(date_column, kind="stable")
    split = int(len(ordered) * fraction)
    if not 0 < split < len(ordered):
        raise ValueError("A chronological split requires rows on both sides.")
    return ordered.iloc[:split], ordered.iloc[split:]


def save_bundle(path, bundle):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        staging_path = Path(temporary.name)
    try:
        joblib.dump(bundle, staging_path)
        staging_path.replace(path)
    finally:
        staging_path.unlink(missing_ok=True)


def run():
    # Import lazily so the prediction service does not need MLflow.
    params = load_params()
    data = params["data"]
    settings = params["training"]
    paths = {name: resolve_path(value) for name, value in params["paths"].items()}
    for key in ("raw_train", "raw_later", "raw_holdout"):
        if not paths[key].is_file():
            raise SystemExit(f"Missing {paths[key].name}. Restore the original MP151 dataset in data/raw/.")

    import mlflow
    from mlflow import MlflowClient

    root = resolve_path(".")
    mlflow.set_tracking_uri(f"sqlite:///{root / 'mlflow.db'}")
    mlflow.set_experiment(settings["experiment"])
    name = settings["registered_model"]
    target = data["target_column"]
    date = data["date_column"]
    group = data["group_column"]
    columns = data["numeric_features"] + data["categorical_features"]
    digest = compute_file_sha256(paths["raw_train"])

    train = clean_bakery_dataframe(pd.read_csv(paths["raw_train"]), params)
    later = clean_bakery_dataframe(pd.read_csv(paths["raw_later"]), params, is_training=False)
    fit, validation = chronological_split(train, 1 - settings["validation_fraction"], date)
    candidates = build_candidates(params)
    scores = {}
    for label, candidate in candidates.items():
        with mlflow.start_run(run_name=label) as active:
            mlflow.log_param("model", label)
            mlflow.log_param("data_sha256", digest)
            candidate.fit(fit[columns], fit[target])
            error = mean_absolute_error(validation[target], positive_predictions(candidate, validation[columns]))
            mlflow.log_metric("val_mae", error)
            scores[label] = (float(error), active.info.run_id)

    winner = min(scores, key=lambda label: scores[label][0])
    validation_mae, best_run_id = scores[winner]
    baseline = clone(candidates[winner]).fit(train[columns], train[target])
    later_fit, check = chronological_split(later, settings["later_train_fraction"], date)
    expanded = pd.concat([train, later_fit], ignore_index=True)
    retrained = clone(baseline).fit(expanded[columns], expanded[target])
    baseline_mae = float(mean_absolute_error(check[target], positive_predictions(baseline, check[columns])))
    retrained_mae = float(mean_absolute_error(check[target], positive_predictions(retrained, check[columns])))
    promote = retrained_mae <= settings["promotion_ratio"] * baseline_mae
    champ_model = retrained if promote else baseline

    versions = []
    for label, model, error, example in [
        ("baseline", baseline, baseline_mae, train),
        ("retrained", retrained, retrained_mae, expanded),
    ]:
        with mlflow.start_run(run_name=label):
            mlflow.log_param("model", winner)
            mlflow.log_param("data_sha256", digest)
            if label == "retrained":
                mlflow.log_param("later_sha256", compute_file_sha256(paths["raw_later"]))
            mlflow.log_metrics({"val_mae": validation_mae, "check_mae": error})
            info = mlflow.sklearn.log_model(
                model, name="model", input_example=example[columns].head(3),
                registered_model_name=name, serialization_format="cloudpickle",
            )
            versions.append(info.registered_model_version)

    champ_version = versions[int(promote)]
    MlflowClient().set_registered_model_alias(name, "champion", champ_version)
    save_bundle(paths["model"], {"model": champ_model, "version": str(champ_version)})

    psi = {
        column: population_stability_index(train[column], later[column], settings["psi_bins"])
        for column in data["numeric_features"]
    }
    errors = later.assign(error=np.abs(later[target] - positive_predictions(baseline, later[columns])))
    group_mae = errors.groupby(group)["error"].mean().to_dict()
    most_drifted = max((key for key in psi if psi[key] is not None), key=psi.get, default=None)
    report = {
        "tracking": {
            "experiment_name": settings["experiment"], "best_run_id": best_run_id,
            "registered_model_name": name, "champion_version": int(champ_version), "val_mae": validation_mae,
        },
        "monitoring": {
            "psi": psi, "most_drifted_feature": most_drifted, "mae_by_group": group_mae,
            "worst_served_group": max(group_mae, key=group_mae.get),
            "mae_v1_on_check": baseline_mae, "mae_v2_on_check": retrained_mae,
            "decision": "promote" if promote else "keep",
        },
    }
    paths["drift_report"].parent.mkdir(parents=True, exist_ok=True)
    paths["drift_report"].write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    from mp151.predict_holdout import score_holdout

    score_holdout(params)
    print(f"Saved champion v{champ_version}, monitoring report, and holdout predictions.")


if __name__ == "__main__":
    run()
