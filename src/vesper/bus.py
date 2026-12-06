"""In-process publish/subscribe `EventBus` with bounded history and non-blocking fan-out.

Layer:
    Daemon / Event Bus. Assigns monotonically increasing `seq` numbers to
    every `Event`, retains a rolling backlog (`history=500`) for reconnecting
    `/ws?since=<seq>` clients, and fans out events to per-client bounded
    `asyncio.Queue`s.

Boundaries:
    - In-memory pub/sub only; never serialises JSON or touches sockets.

Feature flags:
    - None.

Concurrency:
    - Runs strictly on the daemon's single `asyncio` event loop; `emit()`
      never blocks.

Invariants:
    - A slow subscriber whose queue fills up is dropped immediately so no
      client can stall the daemon; it can reconnect with `since=last_seq`.

Failure modes:
    - None (`QueueFull` discards the slow subscriber cleanly).

Side effects:
    - Mutates `event.seq` in place on `emit()`.

References:
    - Design v2.0.6 (Protocol & Local API).
"""

import asyncio
import collections

from .protocol import Event


class EventBus:
    """Monotonically sequenced event fan-out bus with reconnect backlog."""

    def __init__(self, history: int = 500):
        """Initialise the bus retaining the last `history` emitted events."""
        self._seq = 0
        self._history: collections.deque[Event] = collections.deque(maxlen=history)
        self._subs: set[asyncio.Queue[Event]] = set()

    def emit(self, event: Event) -> Event:
        """Assign the next `seq`, append to history, and fan out non-blockingly."""
        self._seq += 1
        event.seq = self._seq
        self._history.append(event)
        for q in list(self._subs):
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:  # a slow client must never block the daemon
                self._subs.discard(q)  # drop it; it can reconnect with `since`
        return event

    def subscribe(self, since: int | None = None, maxsize: int = 1000):
        """Returns (queue, backlog). Backlog is every retained event after `since`."""
        q: asyncio.Queue[Event] = asyncio.Queue(maxsize=maxsize)
        backlog = [e for e in self._history if since is not None and e.seq > since]
        self._subs.add(q)
        return q, backlog

    def unsubscribe(self, q: asyncio.Queue[Event]) -> None:
        """Remove subscriber queue `q` from future broadcasts."""
        self._subs.discard(q)

    @property
    def last_seq(self) -> int:
        """Return the highest `seq` assigned so far (`0` before any event)."""
        return self._seq
