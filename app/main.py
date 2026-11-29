from collections.abc import Mapping
from contextlib import ExitStack, asynccontextmanager
import json
import logging
from math import floor, isfinite
import os
from pathlib import Path
from time import perf_counter
from typing import Any

import httpx
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app.demo import build_demo_model
from app.logging_config import prediction_logger
from app.metrics import MONITORED_ROUTES, Metrics
from app.planning import Planner, PlanningResult, PlanningUnavailable
from app.sarvam import LANGUAGES, Sarvam, SarvamError
from app.schemas import PredictionRequest, PredictionResponse
from mp151.config import load_params, resolve_path

logger = logging.getLogger(__name__)
prediction_log = prediction_logger()
frontend = resolve_path("frontend")


def _load_champion_bundle(path: Path) -> tuple[Any, str] | None:
    """Load and validate a saved champion bundle without crashing startup."""
    try:
        bundle = joblib.load(path)
    except Exception:
        logger.exception("Failed to load champion model bundle from %s", path)
        return None

    if not isinstance(bundle, Mapping):
        logger.error("Invalid model bundle at %s: expected mapping, got %s", path, type(bundle).__name__)
        return None

    if "model" not in bundle or "version" not in bundle:
        logger.error("Invalid model bundle at %s: missing required 'model' or 'version' key", path)
        return None

    model = bundle["model"]
    version = bundle["version"]
    if model is None or not callable(getattr(model, "predict", None)):
        logger.error("Invalid model bundle at %s: 'model' has no callable predict method", path)
        return None

    version_text = str(version).strip() if version is not None else ""
    if not version_text:
        logger.error("Invalid model bundle at %s: 'version' must be non-empty", path)
        return None

    return model, version_text


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.metrics = Metrics()
    app.state.metrics_enabled = os.getenv("MP151_METRICS") == "1"
    params = load_params()
    path = resolve_path(params["paths"]["model"])
    app.state.model = None
    app.state.model_version = None
    app.state.mode = "unavailable"

    if path.is_file():
        loaded = _load_champion_bundle(path)
        if loaded is not None:
            app.state.model, app.state.model_version = loaded
            app.state.mode = "champion"
    elif os.getenv("MP151_DEMO") == "1":
        app.state.model = build_demo_model(params)
        app.state.model_version = "demo"
        app.state.mode = "demo"

    report = resolve_path(params["paths"]["drift_report"])
    if report.is_file():
        app.state.report = {**json.loads(report.read_text(encoding="utf-8")), "source": "generated"}
    else:
        findings = load_params(resolve_path("reports/findings.yaml"))
        app.state.report = {
            "source": "supplied",
            "tracking": findings["tracking"],
            "monitoring": findings["monitoring"],
        }
    app.state.metrics.record_model_report(app.state.mode, app.state.report)
    logger.info("MP151 forecast mode is %s", app.state.mode)
    app.state.sarvam = None
    app.state.planner = None
    with ExitStack() as clients:
        sarvam_key = os.getenv("SARVAM_API_KEY", "").strip()
        if sarvam_key:
            sarvam_client = clients.enter_context(httpx.Client(
                base_url="https://api.sarvam.ai",
                headers={"api-subscription-key": sarvam_key},
                timeout=httpx.Timeout(15, connect=5),
            ))
            app.state.sarvam = Sarvam(sarvam_client, app.state.metrics)

        groq_key = os.getenv("GROQ_API_KEY", "").strip()
        groq_client = clients.enter_context(httpx.Client(
            base_url="https://api.groq.com",
            headers={"Authorization": f"Bearer {groq_key}"},
            timeout=httpx.Timeout(8, connect=4),
        )) if groq_key else None

        gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
        gemini_client = clients.enter_context(httpx.Client(
            base_url="https://generativelanguage.googleapis.com",
            headers={"x-goog-api-key": gemini_key},
            timeout=httpx.Timeout(15, connect=5),
        )) if gemini_key else None
        if groq_client is not None or gemini_client is not None:
            app.state.planner = Planner(groq_client, gemini_client, app.state.metrics)
        app.state.metrics.provider_enabled.labels("sarvam").set(app.state.sarvam is not None)
        app.state.metrics.provider_enabled.labels("groq").set(groq_client is not None)
        app.state.metrics.provider_enabled.labels("gemini").set(gemini_client is not None)
        yield


app = FastAPI(title="MP151 Bread Sales", lifespan=lifespan)
app.mount("/assets", StaticFiles(directory=frontend), name="assets")


@app.middleware("http")
async def record_request_metrics(request: Request, call_next):
    metrics = getattr(request.app.state, "metrics", None)
    path = request.url.path
    if metrics is None or path not in MONITORED_ROUTES:
        return await call_next(request)

    start = perf_counter()
    status = 500
    with metrics.in_flight.track_inprogress():
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            metrics.requests.labels(path, f"{status // 100}xx").inc()
            metrics.request_duration.labels(path).observe(perf_counter() - start)
            if status >= 500:
                metrics.server_errors.inc()


@app.get("/", include_in_schema=False)
def dashboard():
    return FileResponse(frontend / "index.html")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ready")
def ready(request: Request):
    if request.app.state.model is None:
        raise HTTPException(503, "The forecast model is unavailable.")
    return {"status": "ready"}


@app.get("/metrics", include_in_schema=False)
def export_metrics(request: Request):
    if not request.app.state.metrics_enabled:
        raise HTTPException(404)
    content = generate_latest(request.app.state.metrics.registry)
    return Response(content, headers={"Content-Type": CONTENT_TYPE_LATEST})


@app.get("/api/model")
def model_status(request: Request):
    return {
        "mode": request.app.state.mode,
        "model_version": request.app.state.model_version,
    }


@app.get("/api/monitoring")
def monitoring(request: Request):
    return request.app.state.report


def predict_sales(payload: PredictionRequest, request: Request) -> PredictionResponse:
    state = request.app.state
    if state.model is None:
        raise HTTPException(503, "The champion model is unavailable. Train it or enable demo mode.")
    features = payload.model_dump()
    start = perf_counter()
    try:
        with state.metrics.inference_duration.time():
            raw_estimate = float(state.model.predict(pd.DataFrame([features]))[0])
    except Exception:
        logger.exception("Model inference failed in %s mode (version=%s)", state.mode, state.model_version)
        raise HTTPException(500, "Prediction failed due to an internal model error.") from None
    if not isfinite(raw_estimate):
        logger.error("Model inference returned non-finite value in %s mode (version=%s)", state.mode, state.model_version)
        raise HTTPException(500, "Prediction failed due to an internal model error.")
    estimate = max(0.0, raw_estimate)
    prediction_log.info("prediction", extra={"fields": {
        **features,
        "prediction": round(estimate, 2),
        "model_version": state.model_version,
        "mode": state.mode,
        "latency_ms": round((perf_counter() - start) * 1000, 2),
    }})
    return PredictionResponse(prediction=estimate, model_version=state.model_version, mode=state.mode)


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest, request: Request):
    result = predict_sales(payload, request)
    request.app.state.metrics.predictions.labels(result.mode).inc()
    return result


@app.get("/api/dashboard")
def dashboard_options(request: Request):
    planner = request.app.state.planner
    return {
        "languages": LANGUAGES if request.app.state.sarvam is not None else {},
        "planning_enabled": planner is not None,
        "planning_providers": [name for _, name, _ in planner.providers] if planner is not None else [],
        "netdata_url": os.getenv("NETDATA_DASHBOARD_URL"),
    }


@app.post("/api/forecast/translation")
def localize_forecast(
    payload: PredictionRequest,
    request: Request,
    language: str = "hi-IN",
    audio: bool = False,
):
    if language not in LANGUAGES:
        raise HTTPException(422, "Choose a supported forecast language.")
    sarvam = request.app.state.sarvam
    if sarvam is None:
        raise HTTPException(503, "Forecast translation is unavailable. Configure SARVAM_API_KEY.")

    result = predict_sales(payload, request)
    loaves = floor(result.prediction + 0.5)
    summary = (
        f"Estimated sales at the {payload.outlet} bakery on this {payload.day_type}: "
        f"{loaves} loaves of bread. "
        "Use this estimate as a starting point and adjust the baking plan for any confirmed orders."
    )
    if result.mode == "demo":
        summary += " This example uses simulated data."

    try:
        if audio:
            return Response(content=sarvam.speak(summary, language), media_type="audio/mpeg")
        return {"language": language, "summary": sarvam.translate(summary, language)}
    except SarvamError:
        raise HTTPException(502, "Sarvam could not prepare the forecast. Try again shortly.") from None


@app.post("/api/forecast/plan", response_model=PlanningResult)
def plan_production(payload: PredictionRequest, request: Request):
    planner = request.app.state.planner
    if planner is None:
        raise HTTPException(503, "Production planning is unavailable. Configure a provider key.")

    result = predict_sales(payload, request)
    try:
        return planner.plan(payload.outlet, payload.day_type, floor(result.prediction + 0.5), result.mode)
    except PlanningUnavailable as exc:
        if exc.quota_exhausted:
            raise HTTPException(429, "The planning services reached their rate limits. Try again later.") from None
        raise HTTPException(502, "The planning services could not prepare a note. Try again shortly.") from None
