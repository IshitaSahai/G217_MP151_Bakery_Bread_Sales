"""Translate forecast summaries and synthesize speech with Sarvam."""

import base64
import binascii
from functools import lru_cache

import httpx

LANGUAGES = {
    "hi-IN": "हिन्दी",
    "bn-IN": "বাংলা",
    "mr-IN": "मराठी",
    "ta-IN": "தமிழ்",
    "te-IN": "తెలుగు",
}


class SarvamError(Exception):
    """The provider could not fulfill the requested operation."""


class Sarvam:
    def __init__(self, client: httpx.Client):
        self.client = client
        self.translate = lru_cache(maxsize=128)(self._translate)

    def _post(self, path: str, payload: dict) -> dict:
        try:
            response = self.client.post(path, json=payload)
            response.raise_for_status()
            data = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise SarvamError from exc
        if not isinstance(data, dict):
            raise SarvamError
        return data

    def _translate(self, summary: str, language: str) -> str:
        translation = self._post("/translate", {
            "input": summary,
            "source_language_code": "en-IN",
            "target_language_code": language,
            "model": "sarvam-translate:v1",
        }).get("translated_text")
        if not isinstance(translation, str) or not translation.strip() or len(translation) > 2500:
            raise SarvamError
        return translation

    def speak(self, summary: str, language: str) -> bytes:
        audios = self._post("/text-to-speech", {
            "text": self.translate(summary, language),
            "language_code": language,
            "model": "bulbul:v3",
            "speaker": "shubh",
            "output_audio_codec": "mp3",
        }).get("audios")
        if not isinstance(audios, list) or not audios or not isinstance(audios[0], str):
            raise SarvamError
        try:
            audio = base64.b64decode(audios[0], validate=True)
        except binascii.Error as exc:
            raise SarvamError from exc
        if not audio:
            raise SarvamError
        return audio
