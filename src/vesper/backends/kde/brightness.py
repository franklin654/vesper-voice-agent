"""Screen brightness adapter via `brightnessctl` with KDE PowerDevil D-Bus fallback.

Layer:
    Backends / KDE. Implements `BrightnessControl` for laptops and systems
    with a kernel backlight under `/sys/class/backlight`.

Boundaries:
    - Clamps brightness to `[1, 100]` percent so the display is never blacked
      out completely.

Feature flags:
    - Populated in `build_kde_backends()` only when `has_system_backlight()`
      is `True` (or overridden).

Concurrency:
    - Async CLI (`brightnessctl`) and `dbus_fast` session-bus calls on the
      daemon's `asyncio` event loop.

Invariants:
    - Tries `brightnessctl` first; falls back to KDE PowerDevil
      (`org.kde.Solid.PowerManagement`) D-Bus when `brightnessctl` is absent
      or fails on the live runner.

Failure modes:
    - Raises `RuntimeError` if neither `brightnessctl` nor PowerDevil succeeds.

Side effects:
    - Adjusts hardware backlight via `brightnessctl` or PowerDevil D-Bus.

References:
    - Phase 2 Guide v2.0.6 (§5.3).
"""

import re
import shutil
from pathlib import Path

from ...handlers.proc import Runner, run_cmd

_PCT_RE = re.compile(r"\((\d+)%\)")
_POWERDEVIL_DEST = "org.kde.Solid.PowerManagement"
_BRIGHTNESS_PATH = "/org/kde/Solid/PowerManagement/Actions/BrightnessControl"
_BRIGHTNESS_IFACE = "org.kde.Solid.PowerManagement.Actions.BrightnessControl"


def has_system_backlight() -> bool:
    """Return `True` if `/sys/class/backlight` exists and contains at least one device."""
    bl = Path("/sys/class/backlight")
    return bl.is_dir() and any(bl.iterdir())


class KdeBrightness:
    """`BrightnessControl` using `brightnessctl` with KDE PowerDevil D-Bus fallback."""

    def __init__(self, runner: Runner = run_cmd):
        """Initialise the brightness adapter with an optional subprocess `runner`."""
        self.runner = runner

    async def _dbus_get_and_max(self) -> tuple[int, int] | None:
        from dbus_fast import Message, MessageType
        from dbus_fast.aio import MessageBus

        bus = await MessageBus().connect()
        try:
            r_cur = await bus.call(
                Message(
                    destination=_POWERDEVIL_DEST,
                    path=_BRIGHTNESS_PATH,
                    interface=_BRIGHTNESS_IFACE,
                    member="brightness",
                )
            )
            r_max = await bus.call(
                Message(
                    destination=_POWERDEVIL_DEST,
                    path=_BRIGHTNESS_PATH,
                    interface=_BRIGHTNESS_IFACE,
                    member="brightnessMax",
                )
            )
            if (
                r_cur.message_type == MessageType.ERROR
                or r_max.message_type == MessageType.ERROR
                or not r_cur.body
                or not r_max.body
            ):
                return None
            return int(r_cur.body[0]), max(1, int(r_max.body[0]))
        finally:
            bus.disconnect()

    async def _dbus_set_percent(self, percent: int) -> bool:
        from dbus_fast import Message, MessageType
        from dbus_fast.aio import MessageBus

        pair = await self._dbus_get_and_max()
        if pair is None:
            return False
        _, bmax = pair
        target = round(bmax * max(1, min(100, percent)) / 100)
        bus = await MessageBus().connect()
        try:
            res = await bus.call(
                Message(
                    destination=_POWERDEVIL_DEST,
                    path=_BRIGHTNESS_PATH,
                    interface=_BRIGHTNESS_IFACE,
                    member="setBrightness",
                    signature="i",
                    body=[target],
                )
            )
            return res.message_type != MessageType.ERROR
        finally:
            bus.disconnect()

    async def get_brightness(self) -> int:
        """Return current backlight brightness percentage (`0`–`100`)."""
        if self.runner is not run_cmd or shutil.which("brightnessctl"):
            rc, out, err = await self.runner("brightnessctl", "-m")
            if rc == 0:
                m = _PCT_RE.search(out) or re.search(r"(\d+)%", out)
                if m:
                    return int(m.group(1))
            if self.runner is not run_cmd:
                raise RuntimeError(err.strip() or f"brightnessctl failed (rc={rc})")
        pair = await self._dbus_get_and_max()
        if pair is not None:
            cur, bmax = pair
            return round(cur * 100 / bmax)
        raise RuntimeError("Could not read screen brightness.")

    async def set_brightness(self, percent: int) -> None:
        """Set backlight brightness percentage, clamped to `[1, 100]`."""
        clamped = max(1, min(100, int(percent)))
        if self.runner is not run_cmd or shutil.which("brightnessctl"):
            rc, _out, err = await self.runner("brightnessctl", "set", f"{clamped}%")
            if rc == 0:
                return
            if self.runner is not run_cmd:
                raise RuntimeError(err.strip() or f"brightnessctl failed (rc={rc})")
        if await self._dbus_set_percent(clamped):
            return
        raise RuntimeError("Could not set screen brightness.")

    async def adjust_brightness(self, delta: int) -> None:
        """Adjust backlight brightness by `delta` percentage points."""
        sign = "+" if delta >= 0 else "-"
        step = abs(int(delta))
        if self.runner is not run_cmd or shutil.which("brightnessctl"):
            rc, _out, err = await self.runner("brightnessctl", "set", f"{step}%{sign}")
            if rc == 0:
                return
            if self.runner is not run_cmd:
                raise RuntimeError(err.strip() or f"brightnessctl failed (rc={rc})")
        cur = await self.get_brightness()
        await self.set_brightness(cur + delta)
