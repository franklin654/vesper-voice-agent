"""Async scheduler `JobRunner` task delivering due reminders and timers.

Layer:
    Data / Scheduler. Runs inside `daemon/__main__.py`'s `TaskGroup`,
    reconciling overdue jobs on start-up, sleeping until the earliest armed
    job or unacknowledged repeat, claiming atomically via `JobStore`, and
    delivering via `EventBus` (`REMINDER_FIRED`) and `notify-send`.

Boundaries:
    - Notification delivery only; never executes arbitrary tools or handlers.

Feature flags:
    - Gated by `features.scheduler`; configured via `[scheduler]`
      (`grace_s`, `repeat_s`, `repeat_max`).

Concurrency:
    - Async task on the daemon's single `asyncio` event loop; woken
      immediately by `wake()` when a reminder is created, cancelled, acked,
      or snoozed.

Invariants:
    - Calls `reconcile()` once before entering the main sleep loop.
    - A job delivered more than 60 s past `due_at_utc` is tagged `late=True`.

Failure modes:
    - Notification failures (`notify-send`) are logged and swallowed so the
      job still transitions to `awaiting_ack` and the runner loop never dies.

Side effects:
    - Emits `EventType.REMINDER_FIRED`, invokes `notify-send -u critical`,
      and updates `jobs` rows in `vesper.db`.

References:
    - Design v2.0.6 (Scheduler), Phase 2 Guide v2.0.6 (§8.4).
"""

import asyncio
import contextlib
import logging
import shutil
from collections.abc import Awaitable, Callable
from datetime import datetime

from ..bus import EventBus
from ..config import SchedulerConfig
from ..handlers.proc import Runner, run_cmd
from ..protocol import reminder_fired
from .store import Job, JobStore

log = logging.getLogger(__name__)

NotifyFn = Callable[[Job, bool], Awaitable[None]]


async def default_notify_send(
    job: Job, late: bool, *, runner: Runner = run_cmd
) -> None:
    """Send a critical desktop notification via `notify-send` if installed."""
    if shutil.which("notify-send") is None:
        return
    title = (
        "Vesper Timer"
        if job.kind == "timer"
        else ("Vesper Reminder (late)" if late else "Vesper Reminder")
    )
    await runner("notify-send", "-u", "critical", title, job.text, timeout=5.0)


class JobRunner:
    """Sleeps until the earliest due job or repeat, claims atomically, and delivers."""

    def __init__(
        self,
        store: JobStore,
        bus: EventBus,
        cfg: SchedulerConfig | None = None,
        *,
        notifier: NotifyFn | None = None,
        runner: Runner = run_cmd,
    ) -> None:
        """Initialise the job runner with `store`, `bus`, `SchedulerConfig`, and optional `notifier`."""
        self.store = store
        self.bus = bus
        self.cfg = cfg or SchedulerConfig()
        self._notifier = notifier
        self._runner = runner
        self._wake = asyncio.Event()

    def wake(self) -> None:
        """Interrupt the runner's sleep so it recomputes the next due time immediately."""
        self._wake.set()

    async def deliver(
        self, job: Job, *, late: bool | None = None, now_utc: datetime | None = None
    ) -> None:
        """Emit `REMINDER_FIRED`, send desktop notification, and mark `job` `awaiting_ack`."""
        now_dt = now_utc or self.store.now_utc()
        is_late = (
            late
            if late is not None
            else (now_dt - job.due_at_utc).total_seconds() > 60.0
        )
        self.bus.emit(reminder_fired(job.id, job.text, late=is_late))
        try:
            if self._notifier is not None:
                await self._notifier(job, is_late)
            else:
                await default_notify_send(job, is_late, runner=self._runner)
        except Exception:
            log.exception(
                "reminder notification failed", extra={"data": {"job_id": job.id}}
            )
        await self.store.mark_awaiting_ack(job.id, now_dt)

    async def reconcile(self, now_utc: datetime | None = None) -> int:
        """Reconcile interrupted / overdue jobs on daemon startup. Returns delivered count."""
        now_dt = now_utc or self.store.now_utc()
        items = await self.store.reconcile(
            now_dt,
            grace_s=self.cfg.grace_s,
            repeat_max=self.cfg.repeat_max,
        )
        for job, late in items:
            await self.deliver(job, late=late, now_utc=now_dt)
        return len(items)

    async def tick(self, now_utc: datetime | None = None) -> int:
        """Run one due-job + repeat pass (useful for deterministic unit tests)."""
        now_dt = now_utc or self.store.now_utc()
        delivered = 0
        for job in await self.store.claim_due(now_dt):
            await self.deliver(job, now_utc=now_dt)
            delivered += 1
        for job in await self.store.check_repeats(
            now_dt, repeat_s=self.cfg.repeat_s, repeat_max=self.cfg.repeat_max
        ):
            await self.deliver(job, now_utc=now_dt)
            delivered += 1
        return delivered

    async def loop(self, shutdown: asyncio.Event) -> None:
        """Long-running daemon task joining `daemon/__main__.py`'s TaskGroup."""
        await self.reconcile()
        while not shutdown.is_set():
            due = await self.store.next_due_utc(repeat_s=self.cfg.repeat_s)
            timeout: float | None = None
            if due is not None:
                timeout = max(0.0, (due - self.store.now_utc()).total_seconds())
            wake_task = asyncio.create_task(self._wake.wait())
            stop_task = asyncio.create_task(shutdown.wait())
            try:
                await asyncio.wait(
                    {wake_task, stop_task},
                    timeout=timeout,
                    return_when=asyncio.FIRST_COMPLETED,
                )
            finally:
                for t in (wake_task, stop_task):
                    if not t.done():
                        t.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await t
            if shutdown.is_set():
                break
            self._wake.clear()
            try:
                await self.tick()
            except Exception:
                log.exception("scheduler tick failed")
