"""Screen brightness adapter via `brightnessctl`, GNOME Power D-Bus, and sysfs/logind fallback.

Layer:
    Backends / GNOME. Implements `BrightnessControl` for laptops and systems
    with a kernel backlight under `/sys/class/backlight`.

Boundaries:
    - Clamps brightness to `[1, 100]` percent so the internal display is never
      blacked out completely.

Feature flags:
    - Populated in `build_gnome_backends()` when `has_system_backlight()` or
      `has_gsd_brightness()` is `True` (or `has_backlight=True`).

Concurrency:
    - Async CLI (`brightnessctl`) and timeout-bounded `dbus_fast`
      session/system-bus calls on the daemon's `asyncio` event loop.

Invariants:
    - Tries `brightnessctl` first; falls back to GNOME Settings Daemon Power
      (`org.gnome.SettingsDaemon.Power.Screen`, GNOME <= 48), and finally to
      direct `/sys/class/backlight` reads paired with unprivileged
      `org.freedesktop.login1.Session.SetBrightness` writes (GNOME 49+).
    - `adjust_brightness()` reads current brightness and clamps `cur + delta`
      into `[1, 100]` before calling `set_brightness()`, guaranteeing relative
      decrements never black out the display at `0%`.

Failure modes:
    - Session/system D-Bus connection or call errors and timeouts are caught
      and logged at `DEBUG` so fallback tiers still execute; raises
      `RuntimeError` only if all tiers fail.

Side effects:
    - Reads `/sys/class/backlight` and adjusts hardware backlight via
      `brightnessctl`, GNOME Power D-Bus, or `systemd-logind` D-Bus.

References:
    - Phase 2 Guide v2.0.6 (§5.3).
"""

import asyncio
import contextlib
import logging
import re
import shutil
import subprocess
from pathlib import Path

from ...handlers.proc import Runner, run_cmd

log = logging.getLogger(__name__)

_PCT_RE = re.compile(r"\((\d+)%\)")
_GSD_POWER_DEST = "org.gnome.SettingsDaemon.Power"
_GSD_POWER_PATH = "/org/gnome/SettingsDaemon/Power"
_GSD_SCREEN_IFACE = "org.gnome.SettingsDaemon.Power.Screen"
_PROPS_IFACE = "org.freedesktop.DBus.Properties"
_LOGIND_DEST = "org.freedesktop.login1"
_LOGIND_SESSION_PATH = "/org/freedesktop/login1/session/auto"
_LOGIND_SESSION_IFACE = "org.freedesktop.login1.Session"


def has_system_backlight() -> bool:
    """Return `True` if `/sys/class/backlight` exists and contains at least one device."""
    bl = Path("/sys/class/backlight")
    return bl.is_dir() and any(bl.iterdir())


def has_gsd_brightness() -> bool:
    """Return `True` if GNOME Settings Daemon exposes a non-negative `Screen.Brightness` property."""
    if shutil.which("busctl") is None:
        return False
    try:
        res = subprocess.run(
            [
                "busctl",
                "--user",
                "--timeout=1",
                "get-property",
                _GSD_POWER_DEST,
                _GSD_POWER_PATH,
                _GSD_SCREEN_IFACE,
                "Brightness",
            ],
            capture_output=True,
            text=True,
            timeout=1.5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    if res.returncode != 0:
        return False
    parts = res.stdout.strip().split()
    if len(parts) < 2 or parts[0] != "i":
        return False
    try:
        return int(parts[1]) >= 0
    except ValueError:
        return False


def _sysfs_backlight_device() -> tuple[str, int, int] | None:
    """Return `(device_name, brightness, max_brightness)` from `/sys/class/backlight`, or `None`."""
    bl = Path("/sys/class/backlight")
    if not bl.is_dir():
        return None
    for dev in sorted(bl.iterdir()):
        cur_p = dev / "brightness"
        max_p = dev / "max_brightness"
        if cur_p.is_file() and max_p.is_file():
            try:
                cur = int(cur_p.read_text(encoding="utf-8").strip())
                bmax = max(1, int(max_p.read_text(encoding="utf-8").strip()))
                return dev.name, cur, bmax
            except (OSError, ValueError):
                continue
    return None


class GnomeBrightness:
    """`BrightnessControl` using `brightnessctl`, GNOME Power D-Bus, and sysfs/logind fallback."""

    def __init__(self, runner: Runner = run_cmd, *, timeout_s: float = 3.0):
        """Initialise the brightness adapter with `runner` and D-Bus `timeout_s` (seconds)."""
        self.runner = runner
        self._timeout_s = timeout_s

    async def _dbus_get_percent(self) -> int | None:
        """Read `Brightness` (`0`–`100`) from `org.gnome.SettingsDaemon.Power.Screen` (GNOME <= 48)."""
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
                        destination=_GSD_POWER_DEST,
                        path=_GSD_POWER_PATH,
                        interface=_PROPS_IFACE,
                        member="Get",
                        signature="ss",
                        body=[_GSD_SCREEN_IFACE, "Brightness"],
                    )
                ),
                timeout=self._timeout_s,
            )
            if res.message_type == MessageType.ERROR or not res.body:
                return None
            val = getattr(res.body[0], "value", res.body[0])
            pct = int(val)
            return pct if pct >= 0 else None
        except Exception as exc:  # noqa: BLE001
            log.debug("GNOME Power D-Bus brightness read failed: %r", exc)
            return None
        finally:
            if bus is not None:
                with contextlib.suppress(Exception):
                    bus.disconnect()

    async def _dbus_set_percent(self, percent: int) -> bool:
        """Write `Brightness` (`1`–`100`) to `org.gnome.SettingsDaemon.Power.Screen` (GNOME <= 48)."""
        from dbus_fast import Message, MessageType, Variant
        from dbus_fast.aio import MessageBus

        clamped = max(1, min(100, int(percent)))
        bus = None
        try:
            bus = await asyncio.wait_for(
                MessageBus().connect(), timeout=self._timeout_s
            )
            res = await asyncio.wait_for(
                bus.call(
                    Message(
                        destination=_GSD_POWER_DEST,
                        path=_GSD_POWER_PATH,
                        interface=_PROPS_IFACE,
                        member="Set",
                        signature="ssv",
                        body=[_GSD_SCREEN_IFACE, "Brightness", Variant("i", clamped)],
                    )
                ),
                timeout=self._timeout_s,
            )
            return res.message_type != MessageType.ERROR
        except Exception as exc:  # noqa: BLE001
            log.debug("GNOME Power D-Bus brightness write failed: %r", exc)
            return False
        finally:
            if bus is not None:
                with contextlib.suppress(Exception):
                    bus.disconnect()

    async def _logind_set_percent(self, percent: int) -> bool:
        """Set raw hardware backlight via `org.freedesktop.login1.Session.SetBrightness` (GNOME 49+)."""
        from dbus_fast import BusType, Message, MessageType
        from dbus_fast.aio import MessageBus

        dev = _sysfs_backlight_device()
        if dev is None:
            return False
        name, _cur, bmax = dev
        target = max(1, round(bmax * max(1, min(100, int(percent))) / 100))
        bus = None
        try:
            bus = await asyncio.wait_for(
                MessageBus(bus_type=BusType.SYSTEM).connect(),
                timeout=self._timeout_s,
            )
            res = await asyncio.wait_for(
                bus.call(
                    Message(
                        destination=_LOGIND_DEST,
                        path=_LOGIND_SESSION_PATH,
                        interface=_LOGIND_SESSION_IFACE,
                        member="SetBrightness",
                        signature="ssu",
                        body=["backlight", name, target],
                    )
                ),
                timeout=self._timeout_s,
            )
            return res.message_type != MessageType.ERROR
        except Exception as exc:  # noqa: BLE001
            log.debug("systemd-logind SetBrightness failed: %r", exc)
            return False
        finally:
            if bus is not None:
                with contextlib.suppress(Exception):
                    bus.disconnect()

    async def get_brightness(self) -> int:
        """Return current backlight brightness percentage (`0`–`100`).

        Raises:
            RuntimeError: If brightness cannot be read via CLI, D-Bus, or sysfs.
        """
        if self.runner is not run_cmd or shutil.which("brightnessctl"):
            rc, out, err = await self.runner("brightnessctl", "-m")
            if rc == 0:
                m = _PCT_RE.search(out) or re.search(r"(\d+)%", out)
                if m:
                    return int(m.group(1))
            if self.runner is not run_cmd:
                raise RuntimeError(err.strip() or f"brightnessctl failed (rc={rc})")
        pct = await self._dbus_get_percent()
        if pct is not None:
            return pct
        dev = _sysfs_backlight_device()
        if dev is not None:
            _name, cur, bmax = dev
            return round(cur * 100 / bmax)
        raise RuntimeError("Could not read screen brightness.")

    async def set_brightness(self, percent: int) -> None:
        """Set backlight brightness percentage, clamped to `[1, 100]`.

        Raises:
            RuntimeError: If brightness cannot be updated via CLI, GNOME D-Bus, or logind.
        """
        clamped = max(1, min(100, int(percent)))
        if self.runner is not run_cmd or shutil.which("brightnessctl"):
            rc, _out, err = await self.runner("brightnessctl", "set", f"{clamped}%")
            if rc == 0:
                return
            if self.runner is not run_cmd:
                raise RuntimeError(err.strip() or f"brightnessctl failed (rc={rc})")
        if await self._dbus_set_percent(clamped):
            return
        if await self._logind_set_percent(clamped):
            return
        raise RuntimeError("Could not set screen brightness.")

    async def adjust_brightness(self, delta: int) -> None:
        """Adjust backlight brightness by `delta` percentage points, clamped to `[1, 100]`.

        Raises:
            RuntimeError: If reading or updating the backlight fails.
        """
        cur = await self.get_brightness()
        target = max(1, min(100, cur + int(delta)))
        await self.set_brightness(target)
