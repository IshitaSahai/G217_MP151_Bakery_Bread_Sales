import json

from fastapi.testclient import TestClient
from prometheus_client.parser import text_string_to_metric_families

from app import main
from test_api import EXAMPLE, without_artifacts


def samples(response):
    return {
        (sample.name, tuple(sorted(sample.labels.items()))): sample.value
        for family in text_string_to_metric_families(response.text)
        for sample in family.samples
    }


def test_metrics_record_requests_and_loaded_findings(monkeypatch, without_artifacts):
    monkeypatch.setenv("MP151_METRICS", "1")
    monkeypatch.setenv("MP151_DEMO", "1")
    with TestClient(main.app) as client:
        assert client.get("/ready").json() == {"status": "ready"}
        assert client.post("/predict", json=EXAMPLE).status_code == 200
        assert client.post("/predict", json={}).status_code == 422
        assert client.get("/private-looking-request").status_code == 404

        response = client.get("/metrics")
        assert "private-looking-request" not in response.text
        assert EXAMPLE["outlet"] in response.text
        data = samples(response)
        assert data["breadline_http_requests_total", (("route", "/predict"), ("status", "2xx"))] == 1
        assert data["breadline_http_requests_total", (("route", "/predict"), ("status", "4xx"))] == 1
        assert data["breadline_predictions_total", (("mode", "demo"),)] == 1
        assert data["breadline_inference_duration_seconds_count", ()] == 1
        assert data["breadline_model_mode", (("mode", "demo"),)] == 1
        assert data["breadline_feature_psi", (("feature", "shelf_hours"), ("source", "supplied"))] > 5
        assert "breadline_generated_max_psi" not in response.text


def test_metrics_opt_in_and_readiness_requires_a_model(monkeypatch, without_artifacts):
    monkeypatch.delenv("MP151_METRICS", raising=False)
    monkeypatch.delenv("MP151_DEMO", raising=False)
    with TestClient(main.app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 503
        assert client.get("/metrics").status_code == 404


def test_generated_report_exposes_drift_alert_metric(monkeypatch, tmp_path, without_artifacts):
    monkeypatch.setenv("MP151_METRICS", "1")
    findings = main.load_params(main.resolve_path("reports/findings.yaml"))
    generated = tmp_path / "reports/drift_report.json"
    generated.parent.mkdir()
    generated.write_text(json.dumps(findings), encoding="utf-8")

    with TestClient(main.app) as client:
        data = samples(client.get("/metrics"))
        assert data["breadline_generated_max_psi", ()] == max(findings["monitoring"]["psi"].values())
        assert data["breadline_feature_psi", (("feature", "shelf_hours"), ("source", "generated"))] > 5
