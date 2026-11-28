import json

import httpx
import pytest
from fastapi.testclient import TestClient

from app import main
from test_api import EXAMPLE, without_artifacts

NOTE = {"tips": ["Stage the first batch before opening.", "Review confirmed orders before baking more."]}


@pytest.mark.parametrize("groq_status", [200, 429, 503])
def test_planning_provider_order_and_fallback(monkeypatch, without_artifacts, groq_status):
    calls = []

    def reply(request):
        payload = json.loads(request.content)
        calls.append(request.url.host)
        if request.url.host == "api.groq.com":
            assert request.headers["authorization"] == "Bearer test-groq"
            assert payload["response_format"]["json_schema"]["strict"]
            assert "simulated example" in payload["messages"][1]["content"]
            if groq_status != 200:
                return httpx.Response(groq_status)
            return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(NOTE)}}]})

        assert request.headers["x-goog-api-key"] == "test-gemini"
        assert "Station Road" in payload["contents"][0]["parts"][0]["text"]
        parts = [{"thought": True, "text": "internal"}, {"text": json.dumps(NOTE)}]
        return httpx.Response(200, json={"candidates": [{"content": {"parts": parts}}]})

    client_factory = httpx.Client

    def client_for_provider(**kwargs):
        return client_factory(transport=httpx.MockTransport(reply), **kwargs)

    monkeypatch.setattr(main.httpx, "Client", client_for_provider)
    monkeypatch.setenv("MP151_DEMO", "1")
    monkeypatch.setenv("MP151_METRICS", "1")
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "test-groq")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini")
    with TestClient(main.app) as client:
        options = client.get("/api/dashboard").json()
        assert options["planning_enabled"]
        assert options["planning_providers"] == ["Groq", "Gemini"]
        provider = "Groq" if groq_status == 200 else "Gemini"
        assert client.post("/api/forecast/plan", json=EXAMPLE).json() == {**NOTE, "provider": provider}
        assert client.post("/api/forecast/plan", json=EXAMPLE).json() == {**NOTE, "provider": provider}

        metrics = client.get("/metrics").text
        outcome = {200: "success", 429: "rate_limited", 503: "error"}[groq_status]
        assert (
            f'breadline_provider_calls_total{{operation="plan",outcome="{outcome}",provider="groq"}} 1.0'
            in metrics
        )
        count = float(groq_status != 200)
        assert f"breadline_planning_fallbacks_total {count}" in metrics

    expected = ["api.groq.com"]
    if groq_status != 200:
        expected.append("generativelanguage.googleapis.com")
    assert calls == expected
