"""JSON lines on stdout: one per forecast, never written to a file."""

from datetime import datetime, timezone
import json
import logging
import sys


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
        entry = {
            "time": datetime.fromtimestamp(record.created, timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        entry.update(getattr(record, "fields", {}))
        return json.dumps(entry)


def prediction_logger() -> logging.Logger:
    logger = logging.getLogger("mp151.predictions")
    if not logger.handlers:
        handler = StdoutHandler()
        handler.setFormatter(JSONFormatter())
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger
