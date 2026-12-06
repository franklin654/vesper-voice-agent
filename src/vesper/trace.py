"""Per-turn latency tracing and JSONL summary statistics.

Layer:
    Core / Observability. Created per turn by `Supervisor` (or wake/STT
    entry points) to record monotonic millisecond milestones and append one
    JSON line per completed turn.

Boundaries:
    - Lightweight timing and file-append utility; must not import daemon,
      audio, or agent modules.

Feature flags:
    - None.

Concurrency:
    - Each `Trace` instance is owned by a single turn on the `asyncio` event
      loop. `dump()` performs a brief synchronous append.

Invariants:
    - All recorded marks are non-negative integers in milliseconds elapsed
      since `Trace.__init__` (`time.monotonic()`).

Failure modes:
    - `dump()` can raise `OSError` if the target directory is not writable;
      `Supervisor` guards trace emission inside its turn `finally` block.

Side effects:
    - `Trace.dump()` creates parent directories and appends a JSON line to
      disk.

References:
    - Implementation Plan v2.0.6 (Trace), `docs/latency-baseline.md`.
"""

import json
import statistics
import time
from datetime import datetime
from pathlib import Path
from typing import Any


class Trace:
    """Millisecond marks since the turn started. One JSON line per turn."""

    def __init__(self, turn_id: str, *, source: str = "typed"):
        """Start a latency trace for `turn_id` with utterance `source`."""
        self.turn_id = turn_id
        self.t0 = time.monotonic()
        self.ts = datetime.now().astimezone().isoformat(timespec="seconds")
        self.marks: dict[str, int] = {}
        self.meta: dict[str, Any] = {
            "source": source,
            "tools": [],
            "asked": False,
            "outcome": "error",
        }

    def mark(self, name: str) -> int:
        """Record a named milestone in milliseconds since the turn started.

        Args:
            name: Milestone label (e.g. `"agent_start"`, `"first_token"`).

        Returns:
            Elapsed time in milliseconds.
        """
        ms = round((time.monotonic() - self.t0) * 1000)
        self.marks[name] = ms
        return ms

    def dump(self, path: str = "trace.jsonl") -> None:
        """Append this turn's marks and metadata as one JSON line to `path`."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "turn_id": self.turn_id,
            "ts": self.ts,
            "meta": self.meta,
            **self.marks,
        }
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload) + "\n")


def summarize(path: str) -> dict[str, dict[str, float]]:
    """p50 and p95 per mark over a trace file."""
    series: dict[str, list[int | float]] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            for key, value in row.items():
                if key not in ("turn_id", "ts", "meta") and isinstance(
                    value, (int, float)
                ):
                    series.setdefault(key, []).append(value)
    out = {}
    for key, values in series.items():
        values.sort()
        p95 = values[min(len(values) - 1, int(0.95 * len(values)))]
        out[key] = {"n": len(values), "p50": statistics.median(values), "p95": p95}
    return out
