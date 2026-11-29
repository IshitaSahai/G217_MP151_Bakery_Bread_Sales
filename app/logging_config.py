"""JSON lines on stdout: one per forecast, never written to a file."""

from collections.abc import Mapping
from datetime import date, datetime, timezone
import json
import logging
import sys
from typing import Any


def _json_default(value: Any) -> Any:
    """Convert NumPy scalars and other non-JSON-native values safely."""
    if hasattr(value, "item") and callable(value.item):
        try:
            native = value.item()
            if native is not value:
                return native
        except Exception:
            pass
    if hasattr(value, "tolist") and callable(value.tolist):
        try:
            return value.tolist()
        except Exception:
            pass
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    try:
        return str(value)
    except Exception:
        return repr(type(value).__name__)


class StdoutHandler(logging.StreamHandler):
    """Write to whatever sys.stdout is at the moment of logging."""

    @property
    def stream(self):
        return sys.stdout

    @stream.setter
    def stream(self, _value):
        pass


class JSONFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        base = {
            "time": datetime.fromtimestamp(record.created, timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        entry = dict(base)
        fields = getattr(record, "fields", None)
        if isinstance(fields, Mapping):
            entry.update(fields)
        try:
            return json.dumps(entry, default=_json_default, allow_nan=False)
        except Exception as exc:
            fallback = {
                **base,
                "logging_error": str(exc),
            }
            return json.dumps(fallback, default=str)


def prediction_logger() -> logging.Logger:
    logger = logging.getLogger("mp151.predictions")
    if not logger.handlers:
        handler = StdoutHandler()
        handler.setFormatter(JSONFormatter())
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger
