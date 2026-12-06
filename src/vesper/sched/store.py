"""SQLite-backed scheduler `JobStore` with atomic claim and restart reconciliation.

Layer:
    Data / Scheduler. Owns CRUD and state transitions on the `jobs` table in
    `vesper.db` (`armed` -> `in_flight` -> `awaiting_ack` -> `done` /
    `missed` / `cancelled`).

Boundaries:
    - SQLite state transitions only; notification delivery lives in
      `JobRunner`.

Feature flags:
    - Gated by `features.scheduler`.

Concurrency:
    - Async SQLite operations on the daemon's `asyncio` event loop.
    - `CLAIM_SQL` atomically transitions `armed` -> `in_flight` so a second
      claimer always observes `rowcount == 0`.

Invariants:
    - All timestamps are normalised to UTC ISO 8601 seconds.
    - `create()` is idempotent via `idempotency_key` (`INSERT OR IGNORE`).

Failure modes:
    - Missing or already-transitioned jobs return `False` / `None`.

Side effects:
    - Reads/writes the `jobs` table in `vesper.db`.

References:
    - Design v2.0.6 (Scheduler), Phase 2 Guide v2.0.6 (§8.4).
"""

import hashlib
import json
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from ..db import Db

CLAIM_SQL = (
    "UPDATE jobs SET status='in_flight', attempts=attempts+1 "
    "WHERE id=? AND status='armed' AND due_at_utc<=?"
)


@dataclass(frozen=True)
class Job:
    """Immutable view of a scheduled job row from `vesper.db`."""

    id: str
    type: str
    status: str
    due_at_utc: datetime
    tz: str
    rrule: str | None
    payload: dict[str, Any]
    approval: dict[str, Any] | None
    idempotency_key: str | None
    attempts: int
    max_attempts: int
    expires_at_utc: datetime | None
    origin: dict[str, Any]
    created_at_utc: datetime
    notified_count: int
    last_notified_utc: datetime | None

    @property
    def text(self) -> str:
        """Return the user-facing reminder/timer text from `payload`."""
        return str(self.payload.get("text", ""))

    @property
    def kind(self) -> str:
        """Return `"reminder"` or `"timer"` from `payload`."""
        return str(self.payload.get("kind", "reminder"))


def _to_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _iso(dt: datetime) -> str:
    return _to_utc(dt).isoformat(timespec="seconds")


def _parse_iso(raw: str | None) -> datetime | None:
    if not raw:
        return None
    dt = datetime.fromisoformat(raw)
    return _to_utc(dt)


def make_idempotency_key(turn_id: str, text: str, due_at_utc: datetime) -> str:
    """Compute a deterministic 32-hex SHA-256 idempotency key for a job."""
    body = f"{turn_id}|{text.strip().lower()}|{_iso(due_at_utc)}"
    return hashlib.sha256(body.encode("utf-8")).hexdigest()[:32]


def _row_to_job(row: Any) -> Job:
    due = _parse_iso(row["due_at_utc"])
    created = _parse_iso(row["created_at_utc"])
    assert due is not None and created is not None
    return Job(
        id=str(row["id"]),
        type=str(row["type"]),
        status=str(row["status"]),
        due_at_utc=due,
        tz=str(row["tz"]),
        rrule=row["rrule"],
        payload=json.loads(row["payload"]),
        approval=json.loads(row["approval"]) if row["approval"] else None,
        idempotency_key=row["idempotency_key"],
        attempts=int(row["attempts"] or 0),
        max_attempts=int(row["max_attempts"] or 3),
        expires_at_utc=_parse_iso(row["expires_at_utc"]),
        origin=json.loads(row["origin"]),
        created_at_utc=created,
        notified_count=int(row["notified_count"] or 0),
        last_notified_utc=_parse_iso(row["last_notified_utc"]),
    )


class JobStore:
    """Owns scheduled `jobs` rows in `vesper.db`."""

    def __init__(self, db: Db, clock: Callable[[], datetime] | None = None) -> None:
        """Initialise the job store backed by `db` and an optional UTC `clock`."""
        self.db = db
        self.clock = clock

    def now_utc(self) -> datetime:
        """Return the current UTC datetime (or injected `clock()`)."""
        now = self.clock() if self.clock is not None else datetime.now(UTC)
        return _to_utc(now)

    async def create(
        self,
        *,
        due_at: datetime,
        tz: str,
        text: str,
        kind: str = "reminder",
        turn_id: str = "",
        utterance: str = "",
        approval: dict[str, Any] | None = None,
        idempotency_key: str | None = None,
        rrule: str | None = None,
        job_type: str = "notify",
    ) -> tuple[Job, bool]:
        """Create an armed job idempotently. Returns `(job, created_new)`."""
        due_utc = _to_utc(due_at)
        idem = idempotency_key or make_idempotency_key(turn_id, text, due_utc)
        job_id = f"job_{uuid.uuid4().hex[:12]}"
        payload = {"text": text, "kind": kind}
        origin = {"turn_id": turn_id, "utterance": utterance}
        now_s = _iso(self.now_utc())
        cur = await self.db.conn.execute(
            """
            INSERT OR IGNORE INTO jobs (
                id, type, status, due_at_utc, tz, rrule, payload, approval,
                idempotency_key, attempts, max_attempts, expires_at_utc,
                origin, created_at_utc, notified_count, last_notified_utc
            ) VALUES (?, ?, 'armed', ?, ?, ?, ?, ?, ?, 0, 3, NULL, ?, ?, 0, NULL)
            """,
            (
                job_id,
                job_type,
                _iso(due_utc),
                tz,
                rrule,
                json.dumps(payload, ensure_ascii=False),
                json.dumps(approval, ensure_ascii=False)
                if approval is not None
                else None,
                idem,
                json.dumps(origin, ensure_ascii=False),
                now_s,
            ),
        )
        await self.db.conn.commit()
        created_new = cur.rowcount == 1
        async with self.db.conn.execute(
            "SELECT * FROM jobs WHERE idempotency_key = ?", (idem,)
        ) as c2:
            row = await c2.fetchone()
        assert row is not None
        return _row_to_job(row), created_new

    async def get(self, job_id: str) -> Job | None:
        """Fetch a single `Job` by `job_id`, or `None` if absent."""
        async with self.db.conn.execute(
            "SELECT * FROM jobs WHERE id = ?", (job_id,)
        ) as cur:
            row = await cur.fetchone()
        return _row_to_job(row) if row is not None else None

    async def list_active(self) -> list[Job]:
        """Return all `armed`, `in_flight`, and `awaiting_ack` jobs ordered by `due_at_utc`."""
        async with self.db.conn.execute(
            "SELECT * FROM jobs WHERE status IN ('armed', 'in_flight', 'awaiting_ack') "
            "ORDER BY due_at_utc ASC"
        ) as cur:
            rows = await cur.fetchall()
        return [_row_to_job(r) for r in rows]

    async def list_awaiting_ack(self) -> list[Job]:
        """Return all `awaiting_ack` jobs ordered by `due_at_utc`."""
        async with self.db.conn.execute(
            "SELECT * FROM jobs WHERE status = 'awaiting_ack' ORDER BY due_at_utc ASC"
        ) as cur:
            rows = await cur.fetchall()
        return [_row_to_job(r) for r in rows]

    async def next_due_utc(self, *, repeat_s: float = 120.0) -> datetime | None:
        """Return earliest wakeup time among `armed` jobs and `awaiting_ack` repeats."""
        candidates: list[datetime] = []
        async with self.db.conn.execute(
            "SELECT MIN(due_at_utc) AS m FROM jobs WHERE status = 'armed'"
        ) as cur:
            row = await cur.fetchone()
            if row is not None and row["m"]:
                dt = _parse_iso(row["m"])
                if dt is not None:
                    candidates.append(dt)
        async with self.db.conn.execute(
            "SELECT last_notified_utc FROM jobs WHERE status = 'awaiting_ack'"
        ) as cur:
            for row in await cur.fetchall():
                last_dt = _parse_iso(row["last_notified_utc"])
                if last_dt is not None:
                    candidates.append(last_dt + timedelta(seconds=repeat_s))
        return min(candidates) if candidates else None

    async def claim_one(self, job_id: str, now_utc: datetime | None = None) -> bool:
        """Atomically claim a single armed job due at or before `now_utc`."""
        now_s = _iso(now_utc or self.now_utc())
        cur = await self.db.conn.execute(CLAIM_SQL, (job_id, now_s))
        await self.db.conn.commit()
        return cur.rowcount == 1

    async def claim_due(self, now_utc: datetime | None = None) -> list[Job]:
        """Atomically claim all due `armed` jobs (second claimer gets rowcount 0)."""
        now_dt = _to_utc(now_utc) if now_utc is not None else self.now_utc()
        now_s = _iso(now_dt)
        async with self.db.conn.execute(
            "SELECT id FROM jobs WHERE status = 'armed' AND due_at_utc <= ? ORDER BY due_at_utc ASC",
            (now_s,),
        ) as cur:
            ids = [str(r["id"]) for r in await cur.fetchall()]
        claimed: list[Job] = []
        for jid in ids:
            if await self.claim_one(jid, now_dt):
                job = await self.get(jid)
                if job is not None:
                    claimed.append(job)
        return claimed

    async def mark_awaiting_ack(
        self, job_id: str, now_utc: datetime | None = None
    ) -> Job | None:
        """Transition `job_id` to `awaiting_ack`, incrementing `notified_count`."""
        now_s = _iso(now_utc or self.now_utc())
        await self.db.conn.execute(
            """
            UPDATE jobs
            SET status = 'awaiting_ack',
                notified_count = notified_count + 1,
                last_notified_utc = ?
            WHERE id = ? AND status IN ('in_flight', 'awaiting_ack')
            """,
            (now_s, job_id),
        )
        await self.db.conn.commit()
        return await self.get(job_id)

    async def check_repeats(
        self,
        now_utc: datetime | None = None,
        *,
        repeat_s: float = 120.0,
        repeat_max: int = 5,
    ) -> list[Job]:
        """Mark exhausted `awaiting_ack` jobs as `missed`, and return jobs ready to repeat."""
        now_dt = _to_utc(now_utc) if now_utc is not None else self.now_utc()
        due_repeats: list[Job] = []
        for job in await self.list_awaiting_ack():
            if job.last_notified_utc is None:
                due_repeats.append(job)
                continue
            elapsed = (now_dt - job.last_notified_utc).total_seconds()
            if elapsed < repeat_s:
                continue
            if job.notified_count >= repeat_max:
                await self.db.conn.execute(
                    "UPDATE jobs SET status = 'missed' WHERE id = ? AND status = 'awaiting_ack'",
                    (job.id,),
                )
                await self.db.conn.commit()
            else:
                due_repeats.append(job)
        return due_repeats

    async def ack(self, job_id: str) -> bool:
        """Mark `job_id` as `done`; returns `True` if an active row was updated."""
        cur = await self.db.conn.execute(
            "UPDATE jobs SET status = 'done' WHERE id = ? AND status IN ('awaiting_ack', 'in_flight', 'armed')",
            (job_id,),
        )
        await self.db.conn.commit()
        return cur.rowcount > 0

    async def snooze(self, job_id: str, new_due: datetime) -> bool:
        """Re-arm `job_id` for `new_due` and reset `notified_count`."""
        cur = await self.db.conn.execute(
            """
            UPDATE jobs
            SET status = 'armed',
                due_at_utc = ?,
                notified_count = 0,
                last_notified_utc = NULL
            WHERE id = ? AND status IN ('awaiting_ack', 'in_flight', 'armed')
            """,
            (_iso(new_due), job_id),
        )
        await self.db.conn.commit()
        return cur.rowcount > 0

    async def cancel(self, job_id: str) -> bool:
        """Mark `job_id` as `cancelled` if `armed` or `awaiting_ack`."""
        cur = await self.db.conn.execute(
            "UPDATE jobs SET status = 'cancelled' WHERE id = ? AND status IN ('armed', 'awaiting_ack')",
            (job_id,),
        )
        await self.db.conn.commit()
        return cur.rowcount > 0

    async def reconcile(
        self,
        now_utc: datetime | None = None,
        *,
        grace_s: float = 3600.0,
        repeat_max: int = 5,
    ) -> list[tuple[Job, bool]]:
        """Reconcile jobs on daemon startup.

        - `in_flight` rows are returned to be re-delivered once.
        - `armed` rows past due within `grace_s` are claimed and returned (with `late=True` if >60s).
        - `armed` rows older than `grace_s` are marked `missed`.
        - `awaiting_ack` rows already at `repeat_max` are marked `missed`; others resume repeating.
        """
        now_dt = _to_utc(now_utc) if now_utc is not None else self.now_utc()
        now_s = _iso(now_dt)
        to_deliver: list[tuple[Job, bool]] = []

        # 1. Re-deliver interrupted in_flight jobs once
        async with self.db.conn.execute(
            "SELECT * FROM jobs WHERE status = 'in_flight' ORDER BY due_at_utc ASC"
        ) as cur:
            for row in await cur.fetchall():
                job = _row_to_job(row)
                late = (now_dt - job.due_at_utc).total_seconds() > 60.0
                to_deliver.append((job, late))

        # 2. Past-due armed jobs: deliver within grace_s, else mark missed
        async with self.db.conn.execute(
            "SELECT * FROM jobs WHERE status = 'armed' AND due_at_utc <= ? ORDER BY due_at_utc ASC",
            (now_s,),
        ) as cur:
            past_armed = [_row_to_job(r) for r in await cur.fetchall()]

        for job in past_armed:
            lag_s = (now_dt - job.due_at_utc).total_seconds()
            if lag_s > grace_s:
                await self.db.conn.execute(
                    "UPDATE jobs SET status = 'missed' WHERE id = ? AND status = 'armed'",
                    (job.id,),
                )
                await self.db.conn.commit()
            elif await self.claim_one(job.id, now_dt):
                fresh = await self.get(job.id)
                if fresh is not None:
                    to_deliver.append((fresh, lag_s > 60.0))

        # 3. Exhausted awaiting_ack jobs -> missed (others keep repeating on schedule)
        await self.db.conn.execute(
            "UPDATE jobs SET status = 'missed' WHERE status = 'awaiting_ack' AND notified_count >= ?",
            (repeat_max,),
        )
        await self.db.conn.commit()
        return to_deliver
