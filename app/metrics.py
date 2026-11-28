"""Low-cardinality service and model telemetry for Netdata's Prometheus collector."""

from contextlib import contextmanager
from time import perf_counter

import httpx
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, ProcessCollector, disable_created_metrics

disable_created_metrics()

BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 20, 30)
MONITORED_ROUTES = frozenset({
    "/", "/health", "/ready", "/predict", "/api/model", "/api/monitoring",
    "/api/dashboard", "/api/forecast/plan", "/api/forecast/translation",
})


class Metrics:
    def __init__(self):
        registry = self.registry = CollectorRegistry()
        ProcessCollector(namespace="breadline", registry=registry)
        self.requests = Counter(
            "breadline_http_requests", "HTTP responses by route and status class.", ("route", "status"), registry=registry,
        )
        self.request_duration = Histogram(
            "breadline_http_duration_seconds", "Time to produce a response.", ("route",),
            buckets=BUCKETS, registry=registry,
        )
        self.in_flight = Gauge("breadline_http_in_flight", "Requests being handled.", registry=registry)
        self.server_errors = Counter("breadline_http_server_errors", "Responses with a 5xx status.", registry=registry)
        self.predictions = Counter("breadline_predictions", "Completed forecast requests.", ("mode",), registry=registry)
        self.inference_duration = Histogram(
            "breadline_inference_duration_seconds", "Model inference duration.",
            buckets=BUCKETS, registry=registry,
        )
        self.provider_calls = Counter(
            "breadline_provider_calls", "Upstream AI requests by outcome.", ("provider", "operation", "outcome"),
            registry=registry,
        )
        self.provider_enabled = Gauge(
            "breadline_provider_enabled", "AI provider configured on the server.", ("provider",), registry=registry,
        )
        self.provider_duration = Histogram(
            "breadline_provider_duration_seconds", "Time spent preparing an upstream response.",
            ("provider", "operation"), buckets=BUCKETS, registry=registry,
        )
        self.fallbacks = Counter(
            "breadline_planning_fallbacks", "Planning requests that attempted a second provider.", registry=registry,
        )
        self.quotas = Counter("breadline_provider_quota_errors", "Upstream rate-limit responses.", registry=registry)
        self.model_mode = Gauge("breadline_model_mode", "Active model mode.", ("mode",), registry=registry)
        self.psi = Gauge(
            "breadline_feature_psi", "PSI from the loaded model report.", ("feature", "source"), registry=registry,
        )
        self.outlet_mae = Gauge(
            "breadline_outlet_mae", "Baseline MAE from the loaded model report.", ("outlet", "source"),
            registry=registry,
        )
        self.check_mae = Gauge(
            "breadline_validation_mae", "Chronological check-set MAE.", ("version", "source"), registry=registry,
        )
        for mode in ("champion", "demo"):
            self.predictions.labels(mode)
        for provider, operation in (("groq", "plan"), ("gemini", "plan"), ("sarvam", "translate"), ("sarvam", "speech")):
            self.provider_duration.labels(provider, operation)
            for outcome in ("success", "rate_limited", "error"):
                self.provider_calls.labels(provider, operation, outcome)

    def record_model_report(self, mode, report):
        for candidate in ("champion", "demo", "unavailable"):
            self.model_mode.labels(candidate).set(candidate == mode)
        source = report["source"]
        monitoring = report["monitoring"]
        for feature, value in monitoring["psi"].items():
            if value is not None:
                self.psi.labels(feature, source).set(value)
        for outlet, value in monitoring["mae_by_group"].items():
            self.outlet_mae.labels(outlet, source).set(value)
        self.check_mae.labels("baseline", source).set(monitoring["mae_v1_on_check"])
        self.check_mae.labels("retrained", source).set(monitoring["mae_v2_on_check"])
        psi_values = [value for value in monitoring["psi"].values() if value is not None]
        if source == "generated" and psi_values:
            Gauge(
                "breadline_generated_max_psi", "Maximum PSI from the generated report.", registry=self.registry,
            ).set(max(psi_values))


@contextmanager
def observe_provider(metrics, provider, operation):
    if metrics is None:
        yield
        return
    start = perf_counter()
    outcome = "success"
    try:
        yield
    except httpx.HTTPStatusError as exc:
        outcome = "rate_limited" if exc.response.status_code == 429 else "error"
        if outcome == "rate_limited":
            metrics.quotas.inc()
        raise
    except Exception:
        outcome = "error"
        raise
    finally:
        metrics.provider_calls.labels(provider, operation, outcome).inc()
        metrics.provider_duration.labels(provider, operation).observe(perf_counter() - start)
