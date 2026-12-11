"""Structured JSON logging with contextvar-bound fields (round/contender/batch ids).

Logs go to stdout as one JSON object per line — shipped to a log store, never a
gitignored file. Secrets and PATs must never be passed as field values.
"""

from __future__ import annotations

import contextlib
import contextvars
import json
import logging
import sys
from datetime import datetime, timezone
from typing import Any, Iterator

_context: contextvars.ContextVar[dict[str, Any]] = contextvars.ContextVar(
    "vidaio_log_context", default={}
)

REDACTED = "[redacted]"

#: Secret VALUES (never names) that must not appear in any formatted line, each
#: with its JSON-escaped spelling. See `register_secret`.
_secrets: dict[str, str] = {}


def register_secret(value: str) -> None:
    """Scrub this exact value from every line `JsonFormatter` writes from now on.

    A last line of defence, not a licence to log secrets: callers still must not
    pass one as a message or a field. It exists for values that third-party code
    may print (a library that logs request headers, an exception that quotes its
    arguments). Empty and very short values are ignored: scrubbing them would
    damage ordinary text.
    """
    if isinstance(value, str) and len(value) >= 6:
        _secrets[value] = json.dumps(value)[1:-1]


def scrub_secrets(text: str) -> str:
    """`text` with every registered secret replaced by a fixed marker."""
    for raw, escaped in list(_secrets.items()):
        if raw in text:
            text = text.replace(raw, REDACTED)
        if escaped != raw and escaped in text:
            text = text.replace(escaped, REDACTED)
    return text


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        payload.update(_context.get())
        fields = getattr(record, "fields", None)
        if isinstance(fields, dict):
            payload.update(fields)
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        line = json.dumps(payload, default=str)
        return scrub_secrets(line) if _secrets else line


def setup_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.setLevel(level.upper())
    root.handlers[:] = [handler]


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


def restore_levels(*, keep_prefixes: tuple[str, ...] = ("bittensor",)) -> int:
    """Undo third-party level clamps so :func:`setup_logging`'s root level applies again.

    Importing the bittensor SDK "enables default logging" by raising every logger that
    already exists to CRITICAL (level 50), keeping only its own. Any service logger
    created before that import — the scoring worker's, for one — then emits nothing at
    all. Reset every non-SDK logger with an explicit level back to NOTSET and return
    how many were reset.
    """
    reset = 0
    for name, obj in list(logging.root.manager.loggerDict.items()):
        if not isinstance(obj, logging.Logger) or name.startswith(keep_prefixes):
            continue
        if obj.level != logging.NOTSET:
            obj.setLevel(logging.NOTSET)
            reset += 1
    return reset


@contextlib.contextmanager
def bound(**fields: Any) -> Iterator[None]:
    """Bind structured fields to every log line emitted inside the block."""
    merged = dict(_context.get())
    merged.update(fields)
    token = _context.set(merged)
    try:
        yield
    finally:
        _context.reset(token)


def log_fields(**fields: Any) -> dict[str, Any]:
    """Helper for per-call fields: logger.info("msg", extra=log_fields(uid=5))."""
    return {"fields": fields}
