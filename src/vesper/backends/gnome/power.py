"""GNOME session power control (`loginctl lock-session` with GNOME ScreenSaver D-Bus fallback)."""

from ...handlers.proc import Runner, run_cmd

_SCREENSAVER_DEST = "org.gnome.ScreenSaver"
_SCREENSAVER_PATH = "/org/gnome/ScreenSaver"
_SCREENSAVER_IFACE = "org.gnome.ScreenSaver"


class GnomePower:
    def __init__(self, runner: Runner = run_cmd):
        self.runner = runner

    async def _dbus_lock(self) -> bool:
        from dbus_fast import Message, MessageType
        from dbus_fast.aio import MessageBus

        bus = await MessageBus().connect()
        try:
            res = await bus.call(
                Message(
                    destination=_SCREENSAVER_DEST,
                    path=_SCREENSAVER_PATH,
                    interface=_SCREENSAVER_IFACE,
                    member="Lock",
                )
            )
            return res.message_type != MessageType.ERROR
        finally:
            bus.disconnect()

    async def lock_screen(self) -> None:
        rc, _out, err = await self.runner("loginctl", "lock-session")
        if rc == 0:
            return
        if self.runner is not run_cmd:
            raise RuntimeError(err.strip() or f"loginctl lock-session failed (rc={rc})")
        if await self._dbus_lock():
            return
        raise RuntimeError(err.strip() or f"loginctl lock-session failed (rc={rc})")
