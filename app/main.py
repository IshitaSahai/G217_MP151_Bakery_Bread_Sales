from contextlib import asynccontextmanager
import json
import logging
import os

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.demo import build_demo_model
from app.schemas import PredictionRequest, PredictionResponse
from mp151.config import load_params, resolve_path

logger = logging.getLogger(__name__)
frontend = resolve_path("frontend")


@asynccontextmanager
async def lifespan(app: FastAPI):
    params = load_params()
    path = resolve_path(params["paths"]["model"])
    app.state.model = None
    app.state.model_version = None
    app.state.mode = "unavailable"

    if path.is_file():
        bundle = joblib.load(path)
        app.state.model = bundle["model"]
        app.state.model_version = str(bundle["version"])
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
    logger.info("MP151 forecast mode is %s", app.state.mode)
    yield


app = FastAPI(title="MP151 Bread Sales", lifespan=lifespan)
app.mount("/assets", StaticFiles(directory=frontend), name="assets")


@app.get("/", include_in_schema=False)
def dashboard():
    return FileResponse(frontend / "index.html")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/api/model")
def model_status(request: Request):
    return {
        "mode": request.app.state.mode,
        "model_version": request.app.state.model_version,
    }


@app.get("/api/monitoring")
def monitoring(request: Request):
    return request.app.state.report


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest, request: Request):
    state = request.app.state
    if state.model is None:
        raise HTTPException(503, "The champion model is unavailable. Train it or enable demo mode.")
    values = pd.DataFrame([payload.model_dump()])
    estimate = max(0.0, float(state.model.predict(values)[0]))
    return PredictionResponse(prediction=estimate, model_version=state.model_version, mode=state.mode)
