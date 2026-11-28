import json

import pytest
from fastapi.testclient import TestClient

from app import main


EXAMPLE = {
    "outlet": "Station Road", "day_type": "festival", "price_rs": 40,
    "temp_c": 10.7, "footfall_index": 59, "competitor_shops": 6,
    "shelf_hours": 12.2, "orders_previous_day": 173,
}


@pytest.fixture
def without_artifacts(monkeypatch, tmp_path):
    original = main.resolve_path

    def resolve(path):
        return tmp_path / path if path.startswith(("models/", "reports/drift_report")) else original(path)

    monkeypatch.setattr(main, "resolve_path", resolve)


def test_dashboard_and_demo(monkeypatch, without_artifacts):
    monkeypatch.setenv("MP151_DEMO", "1")
    with TestClient(main.app) as client:
        assert "Daily bread forecast" in client.get("/").text
        assert client.get("/assets/dashboard.js").status_code == 200
        assert client.get("/health").json() == {"status": "ok"}
        assert client.get("/api/monitoring").json()["source"] == "supplied"
        assert client.get("/api/model").json()["mode"] == "demo"
        response = client.post("/predict", json=EXAMPLE)
        assert response.status_code == 200
        assert response.json()["prediction"] > 0
        assert response.json()["mode"] == "demo"


@pytest.mark.parametrize("fields", [{"shelf_hours": 26}, {"price_rs": 9}, {"unexpected": 1}, {"price_rs": "40"}])
def test_invalid_prediction(fields, without_artifacts):
    with TestClient(main.app) as client:
        response = client.post("/predict", json={**EXAMPLE, **fields})
        assert response.status_code == 422


def test_requires_model_unless_demo_enabled(monkeypatch, without_artifacts):
    monkeypatch.delenv("MP151_DEMO", raising=False)
    with TestClient(main.app) as client:
        assert client.get("/api/model").json()["mode"] == "unavailable"
        assert client.post("/predict", json=EXAMPLE).status_code == 503


def test_prediction_logs_one_json_line(monkeypatch, without_artifacts, capsys):
    monkeypatch.setenv("MP151_DEMO", "1")
    with TestClient(main.app) as client:
        capsys.readouterr()
        assert client.post("/predict", json=EXAMPLE).status_code == 200
    lines = [line for line in capsys.readouterr().out.splitlines() if '"prediction"' in line]
    assert len(lines) == 1
    entry = json.loads(lines[0])
    assert entry["message"] == "prediction"
    assert entry["outlet"] == "Station Road"
    assert entry["prediction"] > 0
