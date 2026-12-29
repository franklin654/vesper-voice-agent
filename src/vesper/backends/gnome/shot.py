"""GNOME screenshot adapter (`gnome-screenshot`, GNOME Shell D-Bus, and XDG Portal fallback).

Layer:
    Backends / GNOME. Implements `Screenshot` using `gnome-screenshot` when
    installed, falling back to `org.gnome.Shell.Screenshot` over D-Bus and
    then to `org.freedesktop.portal.Screenshot` (`xdg-desktop-portal`) on
    GNOME 42+ Wayland sessions where `Shell.Screenshot` returns
    `AccessDenied` for unprivileged clients.

Boundaries:
    - Assumes `dest` has already been validated by `resolve_allowed()` in
      `handlers/system/shot.py`.

Feature flags:
    - Active on GNOME when `features.system_handlers` is enabled.

Concurrency:
    - Async subprocess (`gnome-screenshot`) and timeout-bounded `dbus_fast`
      session-bus calls on the daemon's `asyncio` event loop.

Invariants:
    - Suppresses flash and cursor capture on `Shell.Screenshot` (`flash=False`,
      `include_cursor=False`) and requests `interactive=False` on the XDG
      Screenshot portal.
    - Non-interactive XDG Portal screenshots capture the full workspace (after
      a one-time desktop portal permission grant on GNOME 42+ Wayland).

Failure modes:
    - Session D-Bus connection or call errors and timeouts are caught and
      logged at `DEBUG`; raises `RuntimeError` when all capture paths fail.

Side effects:
    - Creates parent directories and writes a PNG screenshot to `dest` (moving
      any temporary XDG Portal output file into `dest`).

References:
    - Phase 2 Guide v2.0.6 (§5.3), `docs/setup.md`.
"""

import asyncio
import contextlib
import logging
import shutil
import uuid
from pathlib import Path
from urllib.parse import unquote, urlparse

from ...handlers.proc import Runner, run_cmd

log = logging.getLogger(__name__)

_SHELL_SCREENSHOT_DEST = "org.gnome.Shell.Screenshot"
_SHELL_SCREENSHOT_PATH = "/org/gnome/Shell/Screenshot"
_SHELL_SCREENSHOT_IFACE = "org.gnome.Shell.Screenshot"

_PORTAL_DEST = "org.freedesktop.portal.Desktop"
_PORTAL_PATH = "/org/freedesktop/portal/desktop"
_PORTAL_SCREENSHOT_IFACE = "org.freedesktop.portal.Screenshot"
_PORTAL_REQUEST_IFACE = "org.freedesktop.portal.Request"


class GnomeScreenshot:
    """`Screenshot` invoking `gnome-screenshot`, `org.gnome.Shell.Screenshot`, or XDG Portal."""

    def __init__(self, runner: Runner = run_cmd, *, timeout_s: float = 5.0):
        """Initialise the screenshot adapter with `runner` and D-Bus `timeout_s` (seconds)."""
        self.runner = runner
        self._timeout_s = timeout_s

    async def _dbus_take(self, mode: str, dest: Path) -> bool:
        """Capture a screenshot via `org.gnome.Shell.Screenshot` over session D-Bus."""
        from dbus_fast import Message, MessageType
        from dbus_fast.aio import MessageBus

        bus = None
        try:
            bus = await asyncio.wait_for(
                MessageBus().connect(), timeout=self._timeout_s
            )
            if mode == "active":
                msg = Message(
                    destination=_SHELL_SCREENSHOT_DEST,
                    path=_SHELL_SCREENSHOT_PATH,
                    interface=_SHELL_SCREENSHOT_IFACE,
                    member="ScreenshotWindow",
                    signature="bbbs",
                    body=[True, False, False, str(dest)],
                )
            else:
                msg = Message(
                    destination=_SHELL_SCREENSHOT_DEST,
                    path=_SHELL_SCREENSHOT_PATH,
                    interface=_SHELL_SCREENSHOT_IFACE,
                    member="Screenshot",
                    signature="bbs",
                    body=[False, False, str(dest)],
                )
            res = await asyncio.wait_for(bus.call(msg), timeout=self._timeout_s)
            if res.message_type == MessageType.ERROR:
                return False
            return bool(res.body[0]) if res.body else True
        except Exception as exc:  # noqa: BLE001
            log.debug("GNOME Shell.Screenshot D-Bus call failed: %r", exc)
            return False
        finally:
            if bus is not None:
                with contextlib.suppress(Exception):
                    bus.disconnect()

    async def _portal_take(self, dest: Path) -> bool:
        """Capture a screenshot via `org.freedesktop.portal.Screenshot` (`interactive=False`)."""
        from dbus_fast import Message, MessageType, Variant
        from dbus_fast.aio import MessageBus

        bus = None
        try:
            bus = await asyncio.wait_for(
                MessageBus().connect(), timeout=self._timeout_s
            )
            token = f"vesper_{uuid.uuid4().hex[:12]}"
            sender = (bus.unique_name or "").lstrip(":").replace(".", "_")
            expected_path = (
                f"/org/freedesktop/portal/desktop/request/{sender}/{token}"
                if sender
                else ""
            )
            fut: asyncio.Future[tuple[int, dict]] = (
                asyncio.get_running_loop().create_future()
            )
            handle_holder = [expected_path]

            def _on_msg(msg: Message) -> bool | None:
                if (
                    msg.message_type == MessageType.SIGNAL
                    and msg.interface == _PORTAL_REQUEST_IFACE
                    and msg.member == "Response"
                    and (not handle_holder[0] or msg.path == handle_holder[0])
                    and not fut.done()
                    and msg.body
                    and len(msg.body) >= 2
                ):
                    raw_res = getattr(msg.body[1], "value", msg.body[1])
                    fut.set_result(
                        (
                            int(msg.body[0]),
                            raw_res if isinstance(raw_res, dict) else {},
                        )
                    )
                return None

            bus.add_message_handler(_on_msg)
            await asyncio.wait_for(
                bus.call(
                    Message(
                        destination="org.freedesktop.DBus",
                        path="/org/freedesktop/DBus",
                        interface="org.freedesktop.DBus",
                        member="AddMatch",
                        signature="s",
                        body=[
                            f"type='signal',interface='{_PORTAL_REQUEST_IFACE}',member='Response'"
                        ],
                    )
                ),
                timeout=self._timeout_s,
            )
            reply = await asyncio.wait_for(
                bus.call(
                    Message(
                        destination=_PORTAL_DEST,
                        path=_PORTAL_PATH,
                        interface=_PORTAL_SCREENSHOT_IFACE,
                        member="Screenshot",
                        signature="sa{sv}",
                        body=[
                            "",
                            {
                                "interactive": Variant("b", False),
                                "handle_token": Variant("s", token),
                            },
                        ],
                    )
                ),
                timeout=self._timeout_s,
            )
            if reply.message_type == MessageType.ERROR:
                return False
            if reply.body:
                handle_holder[0] = str(reply.body[0])

            code, results = await asyncio.wait_for(fut, timeout=self._timeout_s)
            if code != 0:
                return False
            uri_var = results.get("uri")
            uri = str(getattr(uri_var, "value", uri_var) or "")
            if not uri:
                return False
            parsed = urlparse(uri)
            src_path = (
                Path(unquote(parsed.path)) if parsed.scheme == "file" else Path(uri)
            )
            if not src_path.is_file():
                return False
            if src_path.resolve() != dest.resolve():
                shutil.copy2(src_path, dest)
                with contextlib.suppress(OSError):
                    src_path.unlink()
            return True
        except Exception as exc:  # noqa: BLE001
            log.debug("XDG Desktop Portal Screenshot failed: %r", exc)
            return False
        finally:
            if bus is not None:
                with contextlib.suppress(Exception):
                    bus.disconnect()

    async def take(self, mode: str, dest: Path) -> Path:
        """Capture an `"active"` (`-w`) or `"full"` screenshot to `dest` and return `dest`.

        Raises:
            RuntimeError: If screenshot capture fails across CLI, Shell D-Bus, and XDG Portal.
        """
        dest.parent.mkdir(parents=True, exist_ok=True)
        if self.runner is not run_cmd or shutil.which("gnome-screenshot"):
            argv = (
                ["gnome-screenshot", "-w", "-f", str(dest)]
                if mode == "active"
                else ["gnome-screenshot", "-f", str(dest)]
            )
            rc, _out, err = await self.runner(*argv)
            if rc == 0:
                return dest
            if self.runner is not run_cmd:
                raise RuntimeError(err.strip() or f"gnome-screenshot failed (rc={rc})")
        if await self._dbus_take(mode, dest):
            return dest
        if await self._portal_take(dest):
            return dest
        raise RuntimeError(
            "Could not take GNOME screenshot (install gnome-screenshot or grant XDG Screenshot portal access)."
        )
