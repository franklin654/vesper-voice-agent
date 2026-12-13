"""KDE Plasma 6 Wayland desktop adapter package and `build_kde_backends` factory.

Layer:
    Backends / KDE. Wires all 9 concrete Plasma 6 / Wayland adapters
    (`XdgAppLauncher`, `WpctlAudio`, `MprisMedia`, `KdeBrightness`,
    `NmBluezNetwork`, `SpectacleScreenshot`, `WaylandClipboard`,
    `LoginctlPower`, `KWinWindowManager`) into a `Backends` bundle.

Boundaries:
    - Desktop adapter assembly only; never enforces handler policy.

Feature flags:
    - Selected when `detect_desktop()` resolves `"kde"` or `"plasma"`.
      `brightness` is populated only when `/sys/class/backlight` is non-empty
      (or `has_backlight=True`).

Concurrency:
    - Factory is synchronous; all constructed adapters are async.

Invariants:
    - Every CLI-backed adapter accepts an injectable `runner` for unit tests.

Failure modes:
    - None at construction time; D-Bus connections open lazily on first use.

Side effects:
    - Probes `/sys/class/backlight` unless `has_backlight` is passed explicitly.

References:
    - Phase 2 Guide v2.0.6 (§5.1, §5.3, §6), ADR 0003.
"""

import shutil
from pathlib import Path

from ...handlers.proc import Runner, run_cmd
from ..base import Backends, WindowManager
from .apps import XdgAppLauncher
from .audio import WpctlAudio
from .brightness import KdeBrightness, has_system_backlight
from .clip import WaylandClipboard
from .media import MprisMedia
from .net import NmBluezNetwork
from .power import LoginctlPower
from .shot import SpectacleScreenshot
from .windows import KWinWindowManager


def build_kde_backends(
    *,
    runner: Runner = run_cmd,
    has_backlight: bool | None = None,
    windows: WindowManager | None = None,
    check_bins: bool | None = None,
) -> Backends:
    """Build the KDE Plasma 6 `Backends` bundle with optional test overrides."""
    backlight_ok = (
        has_backlight if has_backlight is not None else has_system_backlight()
    )
    probe = (runner is run_cmd) if check_bins is None else check_bins

    def _has_any(*bins: str) -> bool:
        return (not probe) or any(shutil.which(b) is not None for b in bins)

    return Backends(
        desktop="kde",
        apps=XdgAppLauncher(runner=runner),
        audio=WpctlAudio(runner=runner) if _has_any("wpctl") else None,
        media=MprisMedia(runner=runner),
        brightness=KdeBrightness(runner=runner) if backlight_ok else None,
        network=(
            NmBluezNetwork(runner=runner) if _has_any("nmcli", "bluetoothctl") else None
        ),
        screenshot=(
            SpectacleScreenshot(runner=runner) if _has_any("spectacle") else None
        ),
        clipboard=WaylandClipboard(runner=runner),
        power=LoginctlPower(runner=runner) if _has_any("loginctl") else None,
        windows=windows if windows is not None else KWinWindowManager(),
    )


__all__ = [
    "KWinWindowManager",
    "KdeBrightness",
    "LoginctlPower",
    "MprisMedia",
    "NmBluezNetwork",
    "Path",
    "SpectacleScreenshot",
    "WaylandClipboard",
    "WpctlAudio",
    "XdgAppLauncher",
    "build_kde_backends",
]
