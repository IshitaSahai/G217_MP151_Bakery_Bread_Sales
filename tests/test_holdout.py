import joblib
import mlflow.sklearn
import pandas as pd
import pytest
from mlflow import MlflowClient
from sklearn.dummy import DummyRegressor

from mp151 import config
from mp151.predict_holdout import score_holdout


def test_holdout_follows_registry_alias_and_preserves_record_order(tmp_path, monkeypatch):
    params = config.load_params()
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    data = params["data"]
    features = {col: [1, 2] for col in data["numeric_features"]}
    features.update(outlet=["Mall Road", "College Gate"], day_type=["weekday", "weekend"])
    frame = pd.DataFrame(features)
    raw = frame.assign(record_id=["R2", "R1"])
    source = config.resolve_path(params["paths"]["raw_holdout"])
    source.parent.mkdir(parents=True)
    raw.to_csv(source, index=False)

    bundle = config.resolve_path(params["paths"]["model"])
    bundle.parent.mkdir()
    baseline = DummyRegressor(strategy="constant", constant=10).fit(frame, [10, 10])
    joblib.dump({"model": baseline, "version": "1"}, bundle)
    assert pd.read_csv(score_holdout(params)).prediction.tolist() == [10, 10]

    candidate = DummyRegressor(strategy="constant", constant=12.3456).fit(frame, [12, 12])
    model_dir = tmp_path / "registered"
    mlflow.sklearn.save_model(candidate, model_dir, serialization_format="cloudpickle", pip_requirements=[])
    client = MlflowClient(tracking_uri=f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    name = params["training"]["registered_model"]
    client.create_registered_model(name)
    version = client.create_model_version(name, source="registered")
    client.set_registered_model_alias(name, "champion", version.version)

    scored = pd.read_csv(score_holdout(params))
    assert list(scored.columns) == ["record_id", "prediction"]
    assert scored.record_id.tolist() == ["R2", "R1"]
    assert scored.prediction.tolist() == [12.35, 12.35]

    raw.assign(record_id="R2").to_csv(source, index=False)
    with pytest.raises(ValueError, match="unique"):
        score_holdout(params)
