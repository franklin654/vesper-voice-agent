"""GNOME Wayland/X11 desktop adapter package and `build_gnome_backends` factory.

Layer:
    Backends / GNOME. Wires all 9 concrete GNOME desktop adapters
    (`XdgAppLauncher`, `WpctlAudio`, `MprisMedia`, `GnomeBrightness`,
    `NmBluezNetwork`, `GnomeScreenshot`, `GnomeClipboard`, `GnomePower`,
    `GnomeWindowManager`) into a `Backends` bundle.

Boundaries:
    - Desktop adapter assembly only; never enforces handler policy, risk
      confirmation, or undo tracking.

Feature flags:
    - Selected when `detect_desktop()` resolves `"gnome"`. `brightness` is
      populated when `/sys/class/backlight` is non-empty, when GNOME Settings
      Daemon exposes a valid screen brightness over D-Bus, or when
      `has_backlight=True`.

Concurrency:
    - Factory is synchronous; all constructed adapters are async and run on
      the daemon's single `asyncio` event loop.

Invariants:
    - Every CLI-backed adapter accepts an injectable `runner` for unit tests.
    - When `runner is run_cmd` (unless `check_bins=False`), binary-only
      adapters probe `shutil.which` so missing tools degrade cleanly via
      `Registry.apply_backend()`.

Failure modes:
    - None at construction time; D-Bus connections open lazily on first use.

Side effects:
    - Probes `/sys/class/backlight` and `PATH` unless overridden.

References:
    - Phase 2 Guide v2.0.6 (§5.1, §5.3, §6), ADR 0003.
"""

import shutil

from ...handlers.proc import Runner, run_cmd
from ..base import Backends, WindowManager
from .apps import XdgAppLauncher
from .audio import WpctlAudio
from .brightness import (
    GnomeBrightness,
    has_gsd_brightness,
    has_system_backlight,
)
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
    check_bins: bool | None = None,
) -> Backends:
    """Build the GNOME `Backends` bundle with optional test overrides.

    Args:
        runner: Async subprocess runner injected into CLI-backed adapters.
        has_backlight: Explicit override for internal backlight availability;
            probes `/sys/class/backlight` (and GNOME Power D-Bus when
            `check_bins` is enabled) when `None`.
        windows: Optional pre-built `WindowManager` (e.g. `FakeWindowManager`
            in unit tests).
        check_bins: Whether to check `PATH` for required CLI binaries;
            defaults to `True` when `runner is run_cmd`, `False` otherwise.

    Returns:
        Populated `Backends` bundle for `desktop="gnome"`.
    """
    probe = (runner is run_cmd) if check_bins is None else check_bins
    backlight_ok = (
        has_backlight
        if has_backlight is not None
        else (has_system_backlight() or (probe and has_gsd_brightness()))
    )

    def _has_any(*bins: str) -> bool:
        return (not probe) or any(shutil.which(b) is not None for b in bins)

    return Backends(
        desktop="gnome",
        apps=XdgAppLauncher(runner=runner),
        audio=WpctlAudio(runner=runner) if _has_any("wpctl") else None,
        media=MprisMedia(runner=runner),
        brightness=GnomeBrightness(runner=runner) if backlight_ok else None,
        network=(
            NmBluezNetwork(runner=runner) if _has_any("nmcli", "bluetoothctl") else None
        ),
        screenshot=GnomeScreenshot(runner=runner),
        clipboard=(
            GnomeClipboard(runner=runner)
            if _has_any("wl-paste", "wl-copy", "xclip", "xsel")
            else None
        ),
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
    "WpctlAudio",
    "XdgAppLauncher",
    "build_gnome_backends",
]
