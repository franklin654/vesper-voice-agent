"""GNOME desktop adapters (Wayland/X11)."""

from pathlib import Path

from ...handlers.proc import Runner, run_cmd
from ..base import Backends, WindowManager
from .apps import XdgAppLauncher
from .audio import WpctlAudio
from .brightness import GnomeBrightness, has_system_backlight
from .clip import GnomeClipboard
from .media import MprisMedia
from .net import NmBluezNetwork
from .power import GnomePower
from .shot import GnomeScreenshot
from .windows import GnomeWindowManager


def build_gnome_backends(
    *,
    runner: Runner = run_cmd,
    has_backlight: bool | None = None,
    windows: WindowManager | None = None,
) -> Backends:
    backlight_ok = (
        has_backlight if has_backlight is not None else has_system_backlight()
    )
    return Backends(
        desktop="gnome",
        apps=XdgAppLauncher(runner=runner),
        audio=WpctlAudio(runner=runner),
        media=MprisMedia(runner=runner),
        brightness=GnomeBrightness(runner=runner) if backlight_ok else None,
        network=NmBluezNetwork(runner=runner),
        screenshot=GnomeScreenshot(runner=runner),
        clipboard=GnomeClipboard(runner=runner),
        power=GnomePower(runner=runner),
        windows=windows if windows is not None else GnomeWindowManager(),
    )


__all__ = [
    "GnomeBrightness",
    "GnomeClipboard",
    "GnomePower",
    "GnomeScreenshot",
    "GnomeWindowManager",
    "MprisMedia",
    "NmBluezNetwork",
    "Path",
    "WpctlAudio",
    "XdgAppLauncher",
    "build_gnome_backends",
]
