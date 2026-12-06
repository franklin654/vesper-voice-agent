"""SQLite-backed user preference store (`preferences` table in `vesper.db`).

Layer:
    Data / Scheduler. Stores explicit user preferences such as
    `time_word.morning` (`"08:00"`) populated via `vesperctl` or interactive
    `ctx.ask()` answers in `handlers/reminders.py`.

Boundaries:
    - Persistence only; never invents default preference values silently.

Feature flags:
    - Used by `features.scheduler` and `/prefs` HTTP endpoints in `vesper.api`.

Concurrency:
    - Async SQLite queries on the daemon's `asyncio` event loop.

Invariants:
    - `source` must be in `VALID_PREF_SOURCES` (`"user_answer"` or
      `"settings"`).

Failure modes:
    - Empty key/value or invalid `source` raises `ValueError`.

Side effects:
    - Reads/writes the `preferences` table in `vesper.db`.

References:
    - Phase 2 Guide v2.0.6 (§8.1).
"""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime

from ..db import Db

VALID_PREF_SOURCES = frozenset({"user_answer", "settings"})


@dataclass(frozen=True)
class Pref:
    """Single row from the `preferences` table."""

    key: str
    value: str
    source: str
    updated_at_utc: str


def _utc_now(clock: Callable[[], datetime] | None = None) -> str:
    now = clock() if clock is not None else datetime.now(UTC)
    if now.tzinfo is None:
        now = now.replace(tzinfo=UTC)
    return now.astimezone(UTC).isoformat(timespec="seconds")


class Prefs:
    """Stores user-confirmed preferences (e.g. `time_word.morning`) in `vesper.db`."""

    def __init__(self, db: Db, clock: Callable[[], datetime] | None = None) -> None:
        """Initialise the preference store backed by `db` and an optional UTC `clock`."""
        self.db = db
        self.clock = clock

    async def get(self, key: str) -> str | None:
        """Return the stored preference string for `key`, or `None`."""
        async with self.db.conn.execute(
            "SELECT value FROM preferences WHERE key = ?", (key,)
        ) as cur:
            row = await cur.fetchone()
        return str(row["value"]) if row is not None else None

    async def get_entry(self, key: str) -> Pref | None:
        """Return the full `Pref` record for `key`, or `None`."""
        async with self.db.conn.execute(
            "SELECT key, value, source, updated_at_utc FROM preferences WHERE key = ?",
            (key,),
        ) as cur:
            row = await cur.fetchone()
        if row is None:
            return None
        return Pref(
            key=str(row["key"]),
            value=str(row["value"]),
            source=str(row["source"]),
            updated_at_utc=str(row["updated_at_utc"]),
        )

    async def set(self, key: str, value: str, source: str) -> Pref:
        """Upsert `key = value` with validated `source` (`"user_answer"` or `"settings"`).

        Raises:
            ValueError: If `key`/`value` is blank or `source` is invalid.
        """
        k = key.strip()
        v = value.strip()
        if not k or not v:
            raise ValueError("Preference key and value must be non-empty")
        if source not in VALID_PREF_SOURCES:
            raise ValueError(
                f"Invalid preference source {source!r}; expected one of {sorted(VALID_PREF_SOURCES)}"
            )
        ts = _utc_now(self.clock)
        await self.db.conn.execute(
            """
            INSERT INTO preferences (key, value, source, updated_at_utc)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET
                value = excluded.value,
                source = excluded.source,
                updated_at_utc = excluded.updated_at_utc
            """,
            (k, v, source, ts),
        )
        await self.db.conn.commit()
        return Pref(key=k, value=v, source=source, updated_at_utc=ts)

    async def delete(self, key: str) -> bool:
        """Delete `key` from `preferences`; returns `True` if a row was removed."""
        cur = await self.db.conn.execute(
            "DELETE FROM preferences WHERE key = ?", (key,)
        )
        await self.db.conn.commit()
        return cur.rowcount > 0

    async def list_all(self) -> list[Pref]:
        """Return all stored `Pref` entries ordered alphabetically by `key`."""
        async with self.db.conn.execute(
            "SELECT key, value, source, updated_at_utc FROM preferences ORDER BY key ASC"
        ) as cur:
            rows = await cur.fetchall()
        return [
            Pref(
                key=str(r["key"]),
                value=str(r["value"]),
                source=str(r["source"]),
                updated_at_utc=str(r["updated_at_utc"]),
            )
            for r in rows
        ]

    async def as_dict(self) -> dict[str, str]:
        """Return all preferences as a `{key: value}` mapping."""
        return {p.key: p.value for p in await self.list_all()}
