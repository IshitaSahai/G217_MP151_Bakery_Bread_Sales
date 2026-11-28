import base64
import json

import httpx
from fastapi.testclient import TestClient

from app import main
from test_api import EXAMPLE, without_artifacts


def test_translation_and_speech_use_the_same_grounded_forecast(monkeypatch, without_artifacts):
    translation = "स्टेशन रोड पर 322 ब्रेड की अनुमानित बिक्री।"
    audio = b"ID3demo"
    calls = []
    loaves = None

    def sarvam_response(request):
        assert request.url.host == "api.sarvam.ai"
        assert request.headers["api-subscription-key"] == "test-key"
        payload = json.loads(request.content)
        calls.append(request.url.path)
        if request.url.path == "/translate":
            assert payload["target_language_code"] == "hi-IN"
            assert f"{loaves} loaves" in payload["input"]
            assert "simulated data" in payload["input"]
            return httpx.Response(200, json={"translated_text": translation})

        assert request.url.path == "/text-to-speech"
        assert payload["text"] == translation
        assert payload["language_code"] == "hi-IN"
        assert payload["output_audio_codec"] == "mp3"
        return httpx.Response(200, json={"audios": [base64.b64encode(audio).decode()]})

    client_factory = httpx.Client

    def client_for_sarvam(**kwargs):
        return client_factory(transport=httpx.MockTransport(sarvam_response), **kwargs)

    monkeypatch.setattr(main.httpx, "Client", client_for_sarvam)
    monkeypatch.setenv("MP151_DEMO", "1")
    monkeypatch.setenv("SARVAM_API_KEY", "test-key")
    monkeypatch.setenv("NETDATA_DASHBOARD_URL", "http://127.0.0.1:19999")
    with TestClient(main.app) as client:
        options = client.get("/api/dashboard").json()
        assert options["languages"]["hi-IN"] == "हिन्दी"
        assert options["netdata_url"] == "http://127.0.0.1:19999"
        loaves = int(client.post("/predict", json=EXAMPLE).json()["prediction"] + 0.5)
        path = "/api/forecast/translation?language=hi-IN"
        assert client.post(path, json=EXAMPLE).json()["summary"] == translation
        response = client.post(f"{path}&audio=true", json=EXAMPLE)
        assert response.status_code == 200
        assert response.headers["content-type"] == "audio/mpeg"
        assert response.content == audio
        assert client.post("/api/forecast/translation?language=fr-FR", json=EXAMPLE).status_code == 422
    assert calls == ["/translate", "/text-to-speech"]


def test_language_tools_are_optional(monkeypatch, without_artifacts):
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    monkeypatch.setenv("MP151_DEMO", "1")
    with TestClient(main.app) as client:
        assert client.get("/api/dashboard").json()["languages"] == {}
        assert client.post("/predict", json=EXAMPLE).status_code == 200
        assert client.post("/api/forecast/translation", json=EXAMPLE).status_code == 503
