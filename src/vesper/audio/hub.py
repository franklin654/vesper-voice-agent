"""Non-blocking fan-out hub distributing microphone frames to bounded subscriber queues.

Layer:
    Audio / Fan-out. Receives 80 ms PCM frames scheduled onto the daemon's
    `asyncio` event loop by `MicThread` and copies them to every named
    subscriber (`"wake"`, `"stt"`, `"session"`, etc.).

Boundaries:
    - Pure in-memory queue fan-out; never blocks the mic thread or event loop.

Feature flags:
    - None.

Concurrency:
    - `publish()` runs on the daemon's `asyncio` event loop via
      `loop.call_soon_threadsafe`.

Invariants:
    - When a subscriber queue is full, drops the oldest frame (`get_nowait`)
      and logs a rate-limited warning every `drop_warn_interval_s` seconds
      (default `5.0` s).

Failure modes:
    - None; slow consumers drop frames without affecting other subscribers.

Side effects:
    - Emits rate-limited warning logs when subscriber queues overflow.

References:
    - Design v2.0.6 (Audio pipeline).
"""

import asyncio
import logging
import time
from typing import Any

log = logging.getLogger(__name__)


class FrameHub:
    """Copies every mic frame into each subscriber's own bounded queue."""

    def __init__(self, drop_warn_interval_s: float = 5.0):
        """Initialise the hub with a rate-limit interval (`drop_warn_interval_s`, seconds) for drop warnings."""
        self._subs: dict[str, asyncio.Queue[Any]] = {}
        self._drop_warn_interval_s = drop_warn_interval_s
        self._last_warn: dict[str, float] = {}
        self._dropped: dict[str, int] = {}

    def subscribe(self, name: str, maxsize: int = 50) -> asyncio.Queue[Any]:
        """Register a named bounded queue (`maxsize` frames) and return it."""
        q: asyncio.Queue[Any] = asyncio.Queue(maxsize=maxsize)
        self._subs[name] = q
        self._dropped.pop(name, None)
        return q

    def unsubscribe(self, name: str) -> None:
        """Remove subscriber `name` and clear its drop counters."""
        self._subs.pop(name, None)
        self._dropped.pop(name, None)
        self._last_warn.pop(name, None)

    def get(self, name: str) -> asyncio.Queue[Any] | None:
        """Return the active queue for subscriber `name`, or `None`."""
        return self._subs.get(name)

    def publish(self, frame: Any) -> None:
        """Called on the event loop by MicThread. Never blocks."""
        for name, q in list(self._subs.items()):
            if q.full():
                q.get_nowait()  # drop the oldest; never block the mic
                self._dropped[name] = self._dropped.get(name, 0) + 1
                now = time.monotonic()
                if now - self._last_warn.get(name, 0.0) >= self._drop_warn_interval_s:
                    self._last_warn[name] = now
                    log.warning(
                        "audio queue %r full; dropped %d frame(s)",
                        name,
                        self._dropped[name],
                    )
                    self._dropped[name] = 0
            q.put_nowait(frame)
