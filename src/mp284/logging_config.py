"""Reusable structured JSON logging setup for MP284."""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from typing import Any

_PII_FIELDS = frozenset(
    {
        "rider_age",
        "name",
        "full_name",
        "email",
        "phone",
        "address",
        "record_id",
        "user",
        "customer",
    }
)

_STANDARD_RECORD_ATTRS = frozenset(
    {
        "args",
        "asctime",
        "created",
        "exc_info",
        "exc_text",
        "filename",
        "funcName",
        "levelname",
        "levelno",
        "lineno",
        "module",
        "msecs",
        "message",
        "msg",
        "name",
        "pathname",
        "process",
        "processName",
        "relativeCreated",
        "stack_info",
        "thread",
        "threadName",
        "taskName",
    }
)


def _sanitize_value(value: Any) -> Any:
    """Strip PII keys from nested dicts and ensure JSON-serializable values."""
    if isinstance(value, dict):
        return {
            str(k): _sanitize_value(v)
            for k, v in value.items()
            if str(k).lower() not in _PII_FIELDS
        }
    if isinstance(value, (list, tuple)):
        return [_sanitize_value(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


class JsonFormatter(logging.Formatter):
    """Format log records as single-line JSON objects without PII."""

    def format(self, record: logging.LogRecord) -> str:
        """Serialize a log record into one compact JSON line."""
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "event": getattr(record, "event", record.getMessage()),
        }

        for key, value in record.__dict__.items():
            if key in _STANDARD_RECORD_ATTRS or key == "event" or key.startswith("_"):
                continue
            if key.lower() in _PII_FIELDS:
                continue
            payload[key] = _sanitize_value(value)

        return json.dumps(payload, separators=(",", ":"))


class DynamicStdoutHandler(logging.StreamHandler):
    """StreamHandler that always emits to the current sys.stdout."""

    def __init__(self) -> None:
        super().__init__(sys.stdout)

    def emit(self, record: logging.LogRecord) -> None:
        self.stream = sys.stdout
        super().emit(record)


def configure_logging(name: str = "mp284", level: int = logging.INFO) -> logging.Logger:
    """Configure a logger to emit one JSON line per event to sys.stdout only."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False
    logger.handlers.clear()

    handler = DynamicStdoutHandler()
    handler.setLevel(level)
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)
    return logger
