"""Structured JSON logging and per-turn `ContextVar` correlation.

Layer:
    Core / Observability. Configures root logging to emit single-line JSON
    records automatically tagged with the active `turn_id` from `turn_id_var`.

Boundaries:
    - Standard-library logging configuration only; must not log secrets,
      raw audio buffers, or biometric embeddings.

Feature flags:
    - None.

Concurrency:
    - `turn_id_var` is a `contextvars.ContextVar`, so concurrent `asyncio`
      tasks retain isolated turn identifiers automatically.

Invariants:
    - Every formatted log line is valid UTF-8 JSON with `ts` (Unix epoch
      seconds rounded to 3 decimal places), `level`, `msg`, and `turn_id`,
      plus any dict attached via `extra={"data": {...}}`.

Failure modes:
    - `setup_logging(path=...)` raises `OSError` if the log file cannot be
      opened.

Side effects:
    - `setup_logging()` replaces root logging handlers (`force=True`) and
      optionally opens a log file for appending.

References:
    - Design v2.0.6 (Observability).
"""

import contextvars
import json
import logging
import sys
import time
import uuid

turn_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "turn_id", default=None
)


def new_turn_id() -> str:
    """Generate a 12-hex-character turn ID and store it in `turn_id_var`."""
    tid = uuid.uuid4().hex[:12]
    turn_id_var.set(tid)
    return tid


class JsonFormatter(logging.Formatter):
    """Format `logging.LogRecord` instances as single-line JSON objects."""

    def format(self, record: logging.LogRecord) -> str:
        """Serialise `record`, merging `turn_id_var` and `record.data`."""
        payload = {
            "ts": round(time.time(), 3),
            "level": record.levelname,
            "msg": record.getMessage(),
            "turn_id": turn_id_var.get(),
        }
        payload.update(getattr(record, "data", {}) or {})
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def setup_logging(path: str | None = None, level: int = logging.INFO) -> None:
    """Configure root logging with `JsonFormatter` to stderr and an optional file.

    Args:
        path: Optional log file path in addition to `sys.stderr`.
        level: Root logging level (default `logging.INFO`).
    """
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stderr)]
    if path:
        handlers.append(logging.FileHandler(path, encoding="utf-8"))
    for handler in handlers:
        handler.setFormatter(JsonFormatter())
    logging.basicConfig(level=level, handlers=handlers, force=True)
