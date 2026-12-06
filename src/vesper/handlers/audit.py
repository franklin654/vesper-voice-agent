"""SQLite audit log for side-effecting and refused handler invocations.

Layer:
    Handlers / Persistence. Called by `Dispatcher` after every handler call
    or policy refusal to record UTC timestamp, turn/session IDs, tool, risk,
    serialised arguments, outcome, and refusal reason in `vesper.db`.

Boundaries:
    - Persistence only; never enforces policy itself.

Feature flags:
    - None; always active.

Concurrency:
    - Async SQLite writes via `Db.conn` on the daemon's `asyncio` event loop.

Invariants:
    - Unrefused calls that are both `risk == "safe"` and `read_only=True` are
      skipped to avoid noisy read-only audit rows; all other calls and all
      refusals are recorded.

Failure modes:
    - SQLite errors propagate to `Dispatcher._write_audit()`, which logs and
      emits `EventType.HEALTH(component="db", status="degraded")`.

Side effects:
    - Inserts rows into the `audit` table of `vesper.db`.

References:
    - Design v2.0.6 (Audit log), Phase 2 Guide v2.0.6 (§1).
"""

import json
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from ..db import Db
from .result import Result


def _utc_now(clock: Callable[[], datetime] | None = None) -> str:
    now = clock() if clock is not None else datetime.now(UTC)
    if now.tzinfo is None:
        now = now.replace(tzinfo=UTC)
    return now.astimezone(UTC).isoformat(timespec="seconds")


class AuditLog:
    """Records side-effecting handler calls and refusals in vesper.db."""

    def __init__(self, db: Db, clock: Callable[[], datetime] | None = None):
        """Initialise the audit log backed by `db` and an optional UTC `clock`."""
        self.db = db
        self.clock = clock

    async def write(
        self,
        turn: Any,
        handler: Any,
        args: dict[str, Any],
        result: Result,
        *,
        refused: str | None = None,
    ) -> bool:
        """Persist an audit row if the call had side effects or was refused."""
        if refused is None and handler.risk == "safe" and handler.read_only:
            return False
        await self.db.conn.execute(
            """
            INSERT INTO audit (
                ts_utc, turn_id, session_id, source, tool, risk,
                args, ok, summary, refused, utterance
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                _utc_now(self.clock),
                turn.id,
                turn.session_id,
                turn.source,
                handler.id,
                handler.risk,
                json.dumps(args, default=str, ensure_ascii=False),
                1 if result.ok else 0,
                result.summary,
                refused,
                turn.utterance,
            ),
        )
        await self.db.conn.commit()
        return True

    async def recent(self, limit: int = 50) -> list[dict[str, Any]]:
        """Return up to `limit` most recent audit rows, newest first."""
        async with self.db.conn.execute(
            "SELECT * FROM audit ORDER BY id DESC LIMIT ?", (limit,)
        ) as cur:
            rows = await cur.fetchall()
        return [dict(r) for r in rows]
