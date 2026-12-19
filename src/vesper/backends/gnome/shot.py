"""GNOME screenshot adapter (`gnome-screenshot` CLI with GNOME Shell D-Bus fallback)."""

import shutil
from pathlib import Path

from ...handlers.proc import Runner, run_cmd

_SHELL_SCREENSHOT_DEST = "org.gnome.Shell.Screenshot"
_SHELL_SCREENSHOT_PATH = "/org/gnome/Shell/Screenshot"
_SHELL_SCREENSHOT_IFACE = "org.gnome.Shell.Screenshot"


class GnomeScreenshot:
    def __init__(self, runner: Runner = run_cmd):
        self.runner = runner

    async def _dbus_take(self, mode: str, dest: Path) -> bool:
        from dbus_fast import Message, MessageType
        from dbus_fast.aio import MessageBus

        bus = await MessageBus().connect()
        try:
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
            res = await bus.call(msg)
            if res.message_type == MessageType.ERROR:
                return False
            return bool(res.body[0]) if res.body else True
        finally:
            bus.disconnect()

    async def take(self, mode: str, dest: Path) -> Path:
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
        raise RuntimeError("Could not take GNOME screenshot.")
