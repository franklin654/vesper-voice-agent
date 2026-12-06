"""Session screen-lock adapter via `loginctl lock-session`.

Layer:
    Backends / KDE. Implements `PowerControl`.

Boundaries:
    - Screen locking only; shutdown/reboot are out of scope for voice control.

Feature flags:
    - Active on KDE when `features.system_handlers` is enabled.

Concurrency:
    - Async subprocess call on the daemon's `asyncio` event loop.

Invariants:
    - None.

Failure modes:
    - Non-zero `loginctl` exit codes raise `RuntimeError`.

Side effects:
    - Locks the active systemd-logind desktop session.

References:
    - Phase 2 Guide v2.0.6 (§5.3).
"""

from ...handlers.proc import Runner, run_cmd


class LoginctlPower:
    """`PowerControl` implementation calling `loginctl lock-session`."""

    def __init__(self, runner: Runner = run_cmd):
        """Initialise the power adapter with an optional subprocess `runner`."""
        self.runner = runner

    async def lock_screen(self) -> None:
        """Lock the active desktop session via `loginctl lock-session`."""
        rc, _out, err = await self.runner("loginctl", "lock-session")
        if rc != 0:
            raise RuntimeError(err.strip() or f"loginctl lock-session failed (rc={rc})")
