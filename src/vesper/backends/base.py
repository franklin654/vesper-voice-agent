"""Desktop-neutral adapter `Protocol` definitions and the `Backends` bundle.

Layer:
    Backends / Contract. Defines the 9 async desktop-adapter protocols
    (`AppLauncher`, `AudioControl`, `MediaController`, `BrightnessControl`,
    `NetworkControl`, `Screenshot`, `Clipboard`, `PowerControl`,
    `WindowManager`), the `Geometry` and `Win` value types,
    `WindowNotFoundError`, and the `Backends` container inspected by
    `Registry.apply_backend()`.

Boundaries:
    - Pure `typing.Protocol` and dataclass definitions; must not import
      `dbus_fast`, subprocess runners, KDE specifics, or handler modules.

Feature flags:
    - None; handlers declare `needs=(<adapter_name>,)` matching field names
      on `Backends`.

Concurrency:
    - Every adapter method is `async` and must not block the daemon's single
      `asyncio` event loop.

Invariants:
    - A `None` field on `Backends` means that capability is unsupported on
      the current desktop; `Registry.apply_backend()` replaces dependent
      handlers with a friendly error stub and hides them from the LLM.
    - `WindowManager` operations targeting a disappeared window ID must raise
      `WindowNotFoundError`.
    - Volume and brightness percentages are integers (`0`–`100` for volume,
      `1`–`100` for brightness); virtual desktops are 1-based integers.

Failure modes:
    - Adapters raise `WindowNotFoundError` (for missing windows), `ValueError`
      (for invalid arguments such as an out-of-range desktop), or
      `RuntimeError` (for D-Bus / subprocess failures).

Side effects:
    - None in this module (interfaces only).

References:
    - Design v2.0.6 (Desktop backends), Phase 2 Guide v2.0.6 (§5.1, §6),
      ADR 0003.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol


class AppLauncher(Protocol):
    """Protocol for launching desktop entries, URLs, and local media files.

    Implementer guarantees:
        - Launch GUI applications detached (e.g. via `launch_detached`) so
          they survive `vesperd` restarts.
    """

    async def launch_desktop(self, desktop_path: str) -> None:
        """Launch a `.desktop` entry file at `desktop_path`."""
        ...

    async def open_url(self, url: str) -> None:
        """Open an already-validated `http(s)` `url` in the default browser."""
        ...

    async def play_media_file(self, path: str) -> None:
        """Open a validated local audio/video file in a media player."""
        ...


class AudioControl(Protocol):
    """Protocol for reading and mutating default audio-sink volume and mute state."""

    async def get_volume(self) -> tuple[int, bool]:
        """Return `(percent, muted)` for the default audio output sink."""
        ...

    async def set_volume(self, percent: int) -> None:
        """Set default sink volume to `percent` (clamped to `[0, max_percent]`)."""
        ...

    async def adjust_volume(self, delta: int) -> None:
        """Adjust default sink volume by `delta` percentage points (positive or negative)."""
        ...

    async def set_mute(self, muted: bool) -> None:
        """Mute (`True`) or unmute (`False`) the default audio output sink."""
        ...


class MediaController(Protocol):
    """Protocol for controlling desktop media players (e.g. MPRIS2).

    Each method returns the target player name (or `"player"` for CLI fallback)
    and raises `RuntimeError` if no media player is running.
    """

    async def play(self) -> str:
        """Start or resume playback on the active media player."""
        ...

    async def pause(self) -> str:
        """Pause playback on the active media player."""
        ...

    async def play_pause(self) -> str:
        """Toggle play/pause on the active media player."""
        ...

    async def next(self) -> str:
        """Advance to the next track."""
        ...

    async def previous(self) -> str:
        """Return to the previous track."""
        ...

    async def stop(self) -> str:
        """Stop playback."""
        ...

    async def now_playing(self) -> dict[str, str] | None:
        """Return metadata (`title`, `artist`, `status`, `player`) for the active player, or `None`."""
        ...


class BrightnessControl(Protocol):
    """Protocol for reading and adjusting internal display backlight brightness (`1`–`100`%)."""

    async def get_brightness(self) -> int:
        """Return current screen brightness percentage (`0`–`100`)."""
        ...

    async def set_brightness(self, percent: int) -> None:
        """Set screen brightness percentage (implementations clamp to at least `1`%)."""
        ...

    async def adjust_brightness(self, delta: int) -> None:
        """Adjust screen brightness by `delta` percentage points."""
        ...


class NetworkControl(Protocol):
    """Protocol for querying and toggling Wi-Fi and Bluetooth radios."""

    async def get_wifi(self) -> bool:
        """Return `True` if the Wi-Fi radio is enabled."""
        ...

    async def set_wifi(self, enabled: bool) -> None:
        """Enable (`True`) or disable (`False`) the Wi-Fi radio."""
        ...

    async def get_bluetooth(self) -> bool:
        """Return `True` if the Bluetooth adapter is powered on."""
        ...

    async def set_bluetooth(self, enabled: bool) -> None:
        """Power the Bluetooth adapter on (`True`) or off (`False`)."""
        ...


class Screenshot(Protocol):
    """Protocol for capturing full-screen or active-window screenshots."""

    async def take(self, mode: str, dest: Path) -> Path:
        """Capture a screenshot (`"full"` or `"active"`) to `dest` and return `dest`."""
        ...


class Clipboard(Protocol):
    """Protocol for reading and writing plain text on the desktop clipboard."""

    async def read(self) -> str:
        """Return current clipboard text (empty string if unset)."""
        ...

    async def copy_text(self, text: str) -> None:
        """Place `text` on the desktop clipboard."""
        ...


class PowerControl(Protocol):
    """Protocol for session power/lock operations."""

    async def lock_screen(self) -> None:
        """Lock the active desktop session."""
        ...


@dataclass(frozen=True)
class Geometry:
    """Window frame rectangle in compositor pixels."""

    x: int
    y: int
    width: int
    height: int


@dataclass(frozen=True)
class Win:
    """Snapshot of a normal desktop window's identity and state (`desktop` is 1-based)."""

    id: str
    title: str
    app: str
    active: bool = False
    minimized: bool = False
    maximized: bool = False
    fullscreen: bool = False
    desktop: int = 1


class WindowNotFoundError(LookupError):
    """Raised when a window ID no longer exists in the window manager."""


TILE_SIDES: frozenset[str] = frozenset(
    {
        "left",
        "right",
        "top",
        "bottom",
        "top-left",
        "top-right",
        "bottom-left",
        "bottom-right",
    }
)


def normalize_tile_side(side: str) -> str:
    """Normalise spoken or hyphenated tile side names (e.g. `'top left'` -> `'top-left'`).

    Raises:
        ValueError: If `side` does not resolve to one of the 8 supported `TILE_SIDES`.
    """
    key = "-".join(side.strip().lower().replace("_", " ").split())
    if key not in TILE_SIDES:
        raise ValueError(f"Unsupported tile side: {side!r}")
    return key


class WindowManager(Protocol):
    """Protocol for listing, focusing, tiling, moving, and closing desktop windows.

    Implementer guarantees:
        - `list()` returns normal user windows only (excluding panels,
          tooltips, and `skipTaskbar` overlays).
        - Any operation targeting a missing `win_id` raises
          `WindowNotFoundError`.
        - `move_to_desktop()` uses 1-based virtual desktop numbers and raises
          `ValueError` when the requested desktop does not exist.

    Example:
        ```python
        wm = backends.windows
        if wm is not None:
            active = await wm.active()
            if active is not None:
                await wm.tile(active.id, "left")
        ```
    """

    async def list(self) -> list[Win]:
        """Return all normal open desktop windows."""
        ...

    async def active(self) -> Win | None:
        """Return the currently focused window, or `None`."""
        ...

    async def focus(self, win_id: str) -> None:
        """Unminimise (if needed) and focus `win_id`."""
        ...

    async def close(self, win_id: str) -> None:
        """Request that the compositor close `win_id`."""
        ...

    async def set_state(
        self,
        win_id: str,
        *,
        minimized: bool | None = None,
        maximized: bool | None = None,
        fullscreen: bool | None = None,
    ) -> None:
        """Apply any non-`None` window state flags to `win_id`."""
        ...

    async def tile(self, win_id: str, side: str) -> None:
        """Focus and snap `win_id` to `side` (e.g. `"left"`, `"top-right"`)."""
        ...

    async def geometry(self, win_id: str) -> Geometry:
        """Return the current frame `Geometry` of `win_id` in pixels."""
        ...

    async def set_geometry(self, win_id: str, g: Geometry) -> None:
        """Move and resize `win_id` to `g` (used by window undo restoration)."""
        ...

    async def move_to_desktop(self, win_id: str, desktop: int) -> None:
        """Move `win_id` to 1-based virtual `desktop`."""
        ...


@dataclass
class Backends:
    """Adapter bundle resolved for the active desktop; `None` means unsupported."""

    desktop: str | None = None
    apps: AppLauncher | None = None
    audio: AudioControl | None = None
    media: MediaController | None = None
    brightness: BrightnessControl | None = None
    network: NetworkControl | None = None
    screenshot: Screenshot | None = None
    clipboard: Clipboard | None = None
    power: PowerControl | None = None
    windows: WindowManager | None = None

    def has(self, name: str) -> bool:
        """Return `True` if adapter attribute `name` is populated (non-`None`)."""
        return getattr(self, name, None) is not None

    def get(self, name: str) -> Any:
        """Return adapter attribute `name`, or `None` if unsupported."""
        return getattr(self, name, None)
