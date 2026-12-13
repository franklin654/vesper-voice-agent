"""Background `IndexRefresher` daemon task keeping entity indexes fresh.

Layer:
    Data / Index. Joins `daemon/__main__.py`'s `TaskGroup`, waits
    `startup_delay_s` (default `10.0` s) so start-up stays fast, then
    refreshes files/music/recents every `file_interval_s` (`300.0` s) and
    apps/bookmarks every `app_interval_s` (`900.0` s).

Boundaries:
    - Scheduling and error isolation only; indexing logic lives in
      `EntityStore` and its child indexes.

Feature flags:
    - None; always runs inside the daemon.

Concurrency:
    - Async loop on the daemon's `asyncio` event loop; individual indexes
      offload disk walks to worker threads.

Invariants:
    - Never crashes the daemon on an individual index failure; logs the
      exception, keeps serving previous data, and emits `EventType.HEALTH`.

Failure modes:
    - Emits `HEALTH(component="index", status="degraded", index=<name>)` on
      per-index exceptions and `HEALTH(component="index", status="ok")` when
      all refreshed indexes succeed.

Side effects:
    - Triggers periodic index refreshes and emits `HEALTH` events.

References:
    - Phase 2 Guide v2.0.6 (§4.5), ADR 0003.
"""

import asyncio
import contextlib
import logging
import time

from ..bus import EventBus
from ..protocol import Event, EventType
from .store import EntityStore

log = logging.getLogger(__name__)


class IndexRefresher:
    """Refreshes apps every 15 min and files/music incrementally without blocking wake scoring."""

    def __init__(
        self,
        store: EntityStore,
        bus: EventBus,
        *,
        startup_delay_s: float = 10.0,
        app_interval_s: float = 900.0,
        file_interval_s: float = 300.0,
    ):
        """Initialise the refresher with delay and refresh intervals (in seconds)."""
        self.store = store
        self.bus = bus
        self.startup_delay_s = startup_delay_s
        self.app_interval_s = app_interval_s
        self.file_interval_s = file_interval_s
        self._last_app_refresh = 0.0
        self._last_file_refresh = 0.0

    async def _run_step(self, name: str, fn: object, *, full: bool = False) -> bool:
        """Execute one child index refresh, isolating errors and emitting degraded health."""
        try:
            await fn(full=full)  # type: ignore[operator]
            return True
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("index refresh failed for %s; serving previous data", name)
            self.bus.emit(
                Event(
                    type=EventType.HEALTH,
                    data={
                        "component": "index",
                        "status": "degraded",
                        "index": name,
                    },
                )
            )
            return False

    async def refresh_once(
        self, *, include_apps: bool = True, full: bool = False
    ) -> bool:
        """Run one safe refresh cycle (fast app/bookmark indexes first). Returns True if all succeeded."""
        ok = True
        steps: list[tuple[str, object]] = []
        if include_apps:
            steps.append(("apps", self.store.apps.refresh))
            steps.append(("bookmarks", self.store.bookmarks.refresh))
        steps.extend(
            [
                ("recents", self.store.recents.refresh),
                ("files", self.store.files.refresh),
                ("music", self.store.music.refresh),
            ]
        )

        for name, fn in steps:
            if not await self._run_step(name, fn, full=full):
                ok = False

        now = time.monotonic()
        self._last_file_refresh = now
        if include_apps:
            self._last_app_refresh = now
        if ok:
            self.bus.emit(
                Event(
                    type=EventType.HEALTH,
                    data={"component": "index", "status": "ok"},
                )
            )
        return ok

    async def loop(self, shutdown: asyncio.Event) -> None:
        """Daemon background loop: warms fast AppIndex immediately, then runs full schedule."""
        if shutdown.is_set():
            return
        # Populate AppIndex right away (~5 ms) so app.open never waits on large file crawls.
        if await self._run_step("apps", self.store.apps.refresh, full=False):
            self._last_app_refresh = time.monotonic()

        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(shutdown.wait(), timeout=self.startup_delay_s)
        if shutdown.is_set():
            return

        await self.refresh_once(include_apps=True, full=False)

        tick_s = max(1.0, min(self.file_interval_s, self.app_interval_s))
        while not shutdown.is_set():
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(shutdown.wait(), timeout=tick_s)
            if shutdown.is_set():
                break
            now = time.monotonic()
            need_apps = (now - self._last_app_refresh) >= self.app_interval_s
            need_files = (now - self._last_file_refresh) >= self.file_interval_s
            if need_apps or need_files:
                await self.refresh_once(include_apps=need_apps, full=False)
