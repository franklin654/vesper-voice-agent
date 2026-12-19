"""MPRIS media adapter: `dbus-fast` primary on live desktop, `playerctl` CLI fallback/test path."""

import logging

from ...handlers.proc import Runner, run_cmd

log = logging.getLogger(__name__)

_MPRIS_PREFIX = "org.mpris.MediaPlayer2."
_MPRIS_PATH = "/org/mpris/MediaPlayer2"
_PLAYER_IFACE = "org.mpris.MediaPlayer2.Player"
_PROPS_IFACE = "org.freedesktop.DBus.Properties"

_METHOD_MAP = {
    "play": ("Play", "play"),
    "pause": ("Pause", "pause"),
    "play_pause": ("PlayPause", "play-pause"),
    "next": ("Next", "next"),
    "previous": ("Previous", "previous"),
    "stop": ("Stop", "stop"),
}


class MprisMedia:
    """Controls MPRIS2 players: picks Playing, else last Playing, else first listed."""

    def __init__(self, runner: Runner = run_cmd, *, prefer_dbus: bool | None = None):
        self.runner = runner
        # Default to D-Bus on live runner, CLI runner when a fake runner is injected in tests.
        self._prefer_dbus = (runner is run_cmd) if prefer_dbus is None else prefer_dbus
        self._last_playing: str | None = None

    async def _dbus_action(self, method: str) -> str | None:
        from dbus_fast import Message, MessageType
        from dbus_fast.aio import MessageBus

        bus = await MessageBus().connect()
        try:
            reply = await bus.call(
                Message(
                    destination="org.freedesktop.DBus",
                    path="/org/freedesktop/DBus",
                    interface="org.freedesktop.DBus",
                    member="ListNames",
                )
            )
            if reply.message_type == MessageType.ERROR:
                return None
            names = [
                n
                for n in (reply.body[0] if reply.body else [])
                if n.startswith(_MPRIS_PREFIX)
            ]
            if not names:
                return ""

            chosen: str | None = None
            for bus_name in names:
                st = await bus.call(
                    Message(
                        destination=bus_name,
                        path=_MPRIS_PATH,
                        interface=_PROPS_IFACE,
                        member="Get",
                        signature="ss",
                        body=[_PLAYER_IFACE, "PlaybackStatus"],
                    )
                )
                if st.message_type != MessageType.ERROR and st.body:
                    val = getattr(st.body[0], "value", st.body[0])
                    if str(val) == "Playing":
                        chosen = bus_name
                        self._last_playing = bus_name
                        break

            if chosen is None:
                if self._last_playing in names:
                    chosen = self._last_playing
                else:
                    chosen = names[0]

            res = await bus.call(
                Message(
                    destination=chosen,
                    path=_MPRIS_PATH,
                    interface=_PLAYER_IFACE,
                    member=method,
                )
            )
            if res.message_type == MessageType.ERROR:
                return None
            return chosen.removeprefix(_MPRIS_PREFIX)
        finally:
            bus.disconnect()

    async def _act(self, action: str) -> str:
        dbus_method, cli_cmd = _METHOD_MAP[action]
        if self._prefer_dbus:
            try:
                player = await self._dbus_action(dbus_method)
                if player == "":
                    raise RuntimeError("No media player is running.")
                if player is not None:
                    return player
            except RuntimeError:
                raise
            except Exception as exc:  # noqa: BLE001
                log.debug("MPRIS D-Bus failed (%r); falling back to playerctl", exc)

        rc, _out, err = await self.runner("playerctl", cli_cmd)
        if rc != 0:
            raise RuntimeError(err.strip() or "No media player is running.")
        return "player"

    async def play(self) -> str:
        return await self._act("play")

    async def pause(self) -> str:
        return await self._act("pause")

    async def play_pause(self) -> str:
        return await self._act("play_pause")

    async def next(self) -> str:
        return await self._act("next")

    async def previous(self) -> str:
        return await self._act("previous")

    async def stop(self) -> str:
        return await self._act("stop")
