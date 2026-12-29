"""GNOME session screen-lock adapter via `loginctl` with GNOME ScreenSaver D-Bus fallback.

Layer:
    Backends / GNOME. Implements `PowerControl`.

Boundaries:
    - Screen locking only; shutdown and reboot remain out of scope for voice
      control.

Feature flags:
    - Active on GNOME when `features.system_handlers` is enabled.

Concurrency:
    - Async subprocess (`loginctl`) and timeout-bounded `dbus_fast`
      session-bus calls on the daemon's `asyncio` event loop.

Invariants:
    - Prefers `loginctl lock-session` and falls back to
      `org.gnome.ScreenSaver.Lock` over D-Bus on live sessions when `loginctl`
      returns non-zero.

Failure modes:
    - Session D-Bus connection or call errors and timeouts are caught and
      logged at `DEBUG`; raises `RuntimeError` if both `loginctl` and
      `org.gnome.ScreenSaver` fail.

Side effects:
    - Locks the active GNOME desktop session.

References:
    - Phase 2 Guide v2.0.6 (§5.3).
"""

import asyncio
import contextlib
import logging

from ...handlers.proc import Runner, run_cmd

log = logging.getLogger(__name__)

_SCREENSAVER_DEST = "org.gnome.ScreenSaver"
_SCREENSAVER_PATH = "/org/gnome/ScreenSaver"
_SCREENSAVER_IFACE = "org.gnome.ScreenSaver"


class GnomePower:
    """`PowerControl` implementation calling `loginctl lock-session` or GNOME ScreenSaver D-Bus."""

    def __init__(self, runner: Runner = run_cmd, *, timeout_s: float = 3.0):
        """Initialise the power adapter with `runner` and D-Bus `timeout_s` (seconds)."""
        self.runner = runner
        self._timeout_s = timeout_s

    async def _dbus_lock(self) -> bool:
        """Invoke `org.gnome.ScreenSaver.Lock` on the session bus with a call timeout."""
        from dbus_fast import Message, MessageType
        from dbus_fast.aio import MessageBus

        bus = None
        try:
            bus = await asyncio.wait_for(
                MessageBus().connect(), timeout=self._timeout_s
            )
            res = await asyncio.wait_for(
                bus.call(
                    Message(
                        destination=_SCREENSAVER_DEST,
                        path=_SCREENSAVER_PATH,
                        interface=_SCREENSAVER_IFACE,
                        member="Lock",
                    )
                ),
                timeout=self._timeout_s,
            )
            return res.message_type != MessageType.ERROR
        except Exception as exc:  # noqa: BLE001
            log.debug("GNOME ScreenSaver D-Bus lock failed: %r", exc)
            return False
        finally:
            if bus is not None:
                with contextlib.suppress(Exception):
                    bus.disconnect()

    async def lock_screen(self) -> None:
        """Lock the active desktop session via `loginctl lock-session` or GNOME ScreenSaver D-Bus.

        Raises:
            RuntimeError: If locking fails across both CLI and D-Bus paths.
        """
        rc, _out, err = await self.runner("loginctl", "lock-session")
        if rc == 0:
            return
        if self.runner is not run_cmd:
            raise RuntimeError(err.strip() or f"loginctl lock-session failed (rc={rc})")
        if await self._dbus_lock():
            return
        raise RuntimeError(err.strip() or f"loginctl lock-session failed (rc={rc})")
