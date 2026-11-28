"""Generate grounded production-planning suggestions with provider fallback."""

from functools import lru_cache
from typing import Annotated, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from app.metrics import observe_provider

GEMINI_MODEL = "gemini-3.5-flash-lite"
GROQ_MODEL = "openai/gpt-oss-20b"
INSTRUCTIONS = (
    "Give two concise, practical planning tips for the bakery operator. "
    "Suggest one action about staging batches and one about checking orders or demand. "
    "Keep each tip under 25 words. Avoid new quantities, schedules, or promises. "
    "The sales forecast is an estimate. Use plain English."
)
Tip = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=240)]


class PlanningNote(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tips: list[Tip] = Field(min_length=2, max_length=2)


class PlanningResult(PlanningNote):
    provider: Literal["Groq", "Gemini"]


class PlanningUnavailable(Exception):
    def __init__(self, quota_exhausted: bool):
        self.quota_exhausted = quota_exhausted


class Planner:
    def __init__(self, groq: httpx.Client | None, gemini: httpx.Client | None, metrics=None):
        self.providers = [
            (client, name, generate)
            for client, name, generate in (
                (groq, "Groq", groq_response),
                (gemini, "Gemini", gemini_response),
            )
            if client is not None
        ]
        self.metrics = metrics
        self.plan = lru_cache(maxsize=128)(self._plan)

    def _plan(self, outlet: str, day_type: str, loaves: int, mode: str) -> PlanningResult:
        context = f"Patna bakery at {outlet}. Day type: {day_type}. Sales forecast: {loaves} loaves."
        if mode == "demo":
            context += " This is a simulated example."

        failures = []
        for client, provider, generate in self.providers:
            if failures and self.metrics is not None:
                self.metrics.fallbacks.inc()
            try:
                with observe_provider(self.metrics, provider.lower(), "plan"):
                    note = PlanningNote.model_validate_json(generate(client, context))
                return PlanningResult(tips=note.tips, provider=provider)
            except httpx.HTTPStatusError as exc:
                failures.append(exc.response.status_code == 429)
            except (httpx.HTTPError, KeyError, IndexError, TypeError, AttributeError, ValueError):
                failures.append(False)
        raise PlanningUnavailable(quota_exhausted=bool(failures) and all(failures))


def groq_response(client: httpx.Client, context: str) -> str:
    response = client.post("/openai/v1/chat/completions", json={
        "model": GROQ_MODEL,
        "messages": [
            {"role": "system", "content": INSTRUCTIONS},
            {"role": "user", "content": context},
        ],
        "max_completion_tokens": 400,
        "reasoning_effort": "low",
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "planning_note",
                "strict": True,
                "schema": PlanningNote.model_json_schema(),
            },
        },
    })
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]


def gemini_response(client: httpx.Client, context: str) -> str:
    response = client.post(f"/v1beta/models/{GEMINI_MODEL}:generateContent", json={
        "systemInstruction": {"parts": [{"text": INSTRUCTIONS}]},
        "contents": [{"parts": [{"text": context}]}],
        "generationConfig": {
            "maxOutputTokens": 400,
            "thinkingConfig": {"thinkingLevel": "MINIMAL"},
            "responseMimeType": "application/json",
            "responseJsonSchema": PlanningNote.model_json_schema(),
        },
    })
    response.raise_for_status()
    parts = response.json()["candidates"][0]["content"]["parts"]
    return "".join(part.get("text", "") for part in parts if not part.get("thought"))
