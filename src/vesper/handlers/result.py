"""Standard handler return types (`Result` and `Inverse`).

Layer:
    Handlers / Data Model. Every registered handler returns a `Result`;
    reversible handlers attach an `Inverse` describing the compensating
    `Dispatcher.call()` invocation persisted in `undo_log`.

Boundaries:
    - Pure dataclasses and formatting helpers; no I/O or framework imports.

Feature flags:
    - None.

Concurrency:
    - Value objects created per handler execution on the `asyncio` event loop.

Invariants:
    - `Result.summary` should be short and speakable; `LangChainBackend` uses
      it as the fallback answer if the model emits no final text.
    - `Result.for_model()` truncates output to `limit` characters (default
      `4000`) to protect local-model context budgets.

Failure modes:
    - None; `json.dumps(..., default=str)` handles non-JSON-native values.

Side effects:
    - None.

References:
    - Design v2.0.6 (Single tool-call path), Phase 2 Guide v2.0.6 (§1).
"""

import json
from dataclasses import dataclass
from typing import Any


@dataclass
class Inverse:
    """How to undo a reversible handler call; persisted in undo_log."""

    handler_id: str
    args: dict[str, Any]


@dataclass
class Result:
    """Outcome of a single handler call, carrying speakable summary, data, and optional undo."""

    ok: bool
    summary: str = ""  # short and speakable; the empty-answer fallback speaks it
    data: Any = None  # raw result for the agent (JSON-able, truncated when sent)
    error: str | None = None
    inverse: Inverse | None = None

    @staticmethod
    def error_(msg: str) -> "Result":
        """Construct a failed `Result` with `summary` and `error` both set to `msg`."""
        return Result(False, summary=msg, error=msg)

    def for_model(self, limit: int = 4000) -> str:
        """Format this result for the LLM, truncated to `limit` characters."""
        body = self.error or (
            json.dumps(self.data, default=str) if self.data is not None else ""
        )
        if body and body != self.summary:
            text = f"{self.summary}\n{body}" if self.summary else body
        else:
            text = self.summary
        return text[:limit]
