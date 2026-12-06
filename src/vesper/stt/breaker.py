"""Simple consecutive-failure circuit breaker for cloud STT connections.

Layer:
    STT / Resilience. Wraps `SarvamStt` so repeated network or API failures
    open the breaker for `cool_off_s` seconds (default `60.0` s after `3`
    failures) instead of stalling every turn.

Boundaries:
    - Pure monotonic-clock state machine; no I/O or logging.

Feature flags:
    - None; always wraps `SarvamStt`.

Concurrency:
    - Mutated on the daemon's single `asyncio` event loop.

Invariants:
    - Transitions back to closed on `record_success()`.

Failure modes:
    - None.

Side effects:
    - None.

References:
    - Design v2.0.6 (Fault tolerance).
"""

import time


class CircuitBreaker:
    """Closed until `failures` in a row; then open for `cool_off_s`, then one trial."""

    def __init__(self, failures=3, cool_off_s=60.0):
        """Initialise the breaker with consecutive `failures` threshold and `cool_off_s` (seconds)."""
        self.failures, self.cool_off_s = failures, cool_off_s
        self._count, self._opened_at = 0, None

    def allow(self) -> bool:
        """Return `True` if closed or if `cool_off_s` has elapsed for a trial call."""
        if self._opened_at is None:
            return True
        return time.monotonic() - self._opened_at >= self.cool_off_s

    def record_failure(self):
        """Increment consecutive failure count and open the breaker at threshold."""
        self._count += 1
        if self._count >= self.failures:
            self._opened_at = time.monotonic()

    def record_success(self):
        """Reset failure count and close the breaker."""
        self._count, self._opened_at = 0, None
