"""Conversation session ID lifecycle (`SessionIds`) mapped to LangGraph `thread_id`.

Layer:
    Daemon / Session State. Mints and rotates `s-<12-hex>` session IDs across
    turns based on idle expiry (`session.idle_s`, default `600.0` s), manual
    `NEW_SESSION` commands, size-guard rollovers, or restart recovery.

Boundaries:
    - Pure monotonic-clock ID manager; does not touch SQLite or checkpoints.

Feature flags:
    - Configured via `session.idle_s`.

Concurrency:
    - Mutated on the daemon's single `asyncio` event loop.

Invariants:
    - `touch()` is called at the end of every turn so idle duration is
      measured from the end of the previous turn, not its start.

Failure modes:
    - None.

Side effects:
    - Emits structured `session_new` / `session_rolled` info log records.

References:
    - Phase 2 Guide v2.0.6 (§2).
"""

import logging
import time
import uuid
from collections.abc import Callable

log = logging.getLogger(__name__)


class SessionIds:
    """Manages conversation session IDs mapped to LangGraph checkpoint thread_id."""

    def __init__(
        self,
        clock: Callable[[], float] = time.monotonic,
        idle_s: float = 600.0,
    ):
        """Initialise the session ID manager with monotonic `clock` and `idle_s` (seconds)."""
        self._clock = clock
        self.idle_s = idle_s
        self._current: str | None = None
        self._last_activity: float | None = None

    @property
    def current(self) -> str | None:
        """Return the active session ID, or `None` before the first turn."""
        return self._current

    def for_turn(self) -> str:
        """Called when a turn starts. Reuse current id unless idle too long; touch the clock."""
        now = self._clock()
        if (
            self._current is None
            or self._last_activity is None
            or (now - self._last_activity) > self.idle_s
        ):
            reason = "initial" if self._current is None else "idle_expiry"
            return self.new(reason)
        self._last_activity = now
        return self._current

    def touch(self) -> None:
        """Called when a turn ends so idle time is measured from the end of the last turn."""
        if self._current is not None:
            self._last_activity = self._clock()

    def new(self, reason: str = "manual") -> str:
        """Mint and activate a fresh session ID."""
        prev = self._current
        sid = f"s-{uuid.uuid4().hex[:12]}"
        self._current = sid
        self._last_activity = self._clock()
        event_name = "session_rolled" if reason == "size_guard" else "session_new"
        log.info(
            "%s: %s (reason=%s, prev=%s)",
            event_name,
            sid,
            reason,
            prev,
            extra={
                "data": {
                    "event": event_name,
                    "session_id": sid,
                    "reason": reason,
                    "prev": prev,
                }
            },
        )
        return sid
