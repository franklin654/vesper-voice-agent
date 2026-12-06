"""In-memory fake desktop adapters for deterministic unit tests and evals.

Layer:
    Backends / Test Doubles. Implements `FakeWindowManager` satisfying the
    `WindowManager` protocol without touching KWin or D-Bus.

Boundaries:
    - In-memory state only; never spawns subprocesses or opens D-Bus sockets.

Feature flags:
    - None.

Concurrency:
    - Async methods on the test/eval `asyncio` event loop.

Invariants:
    - Records every invocation in `calls` and closed window IDs in
      `closed_ids` for test assertions.
    - Raises `WindowNotFoundError` for missing IDs and `ValueError` for
      out-of-range desktop numbers, matching `KWinWindowManager`.

Failure modes:
    - Same exception contract as `WindowManager`.

Side effects:
    - Mutates in-memory window/geometry dicts only.

References:
    - Phase 2 Guide v2.0.6 (§6).
"""

from dataclasses import replace
from typing import Any

from .base import Geometry, Win, WindowNotFoundError
from .kde.windows import normalize_tile_side

_TILE_GEOMS: dict[str, Geometry] = {
    "left": Geometry(0, 0, 960, 1080),
    "right": Geometry(960, 0, 960, 1080),
    "top": Geometry(0, 0, 1920, 540),
    "bottom": Geometry(0, 540, 1920, 540),
    "top-left": Geometry(0, 0, 960, 540),
    "top-right": Geometry(960, 0, 960, 540),
    "bottom-left": Geometry(0, 540, 960, 540),
    "bottom-right": Geometry(960, 540, 960, 540),
}


class FakeWindowManager:
    """In-memory WindowManager implementing the full Step 6 protocol."""

    def __init__(
        self,
        windows: list[Win] | None = None,
        *,
        geometries: dict[str, Geometry] | None = None,
        desktop_count: int = 4,
    ) -> None:
        """Initialise the fake window manager with initial `windows`, `geometries`, and `desktop_count`."""
        self._windows: dict[str, Win] = {w.id: w for w in (windows or [])}
        self._geoms: dict[str, Geometry] = {
            w.id: (geometries or {}).get(w.id, Geometry(100, 100, 800, 600))
            for w in (windows or [])
        }
        self.desktop_count = desktop_count
        self.calls: list[tuple[str, tuple[Any, ...]]] = []
        self.closed_ids: list[str] = []

    def _require(self, win_id: str) -> Win:
        win = self._windows.get(win_id)
        if win is None:
            raise WindowNotFoundError("That window is gone")
        return win

    async def list(self) -> list[Win]:
        """Return all current fake windows."""
        self.calls.append(("list", ()))
        return list(self._windows.values())

    async def active(self) -> Win | None:
        """Return the active fake window, or `None`."""
        self.calls.append(("active", ()))
        for win in self._windows.values():
            if win.active:
                return win
        return None

    async def focus(self, win_id: str) -> None:
        """Mark `win_id` active and unminimised."""
        self.calls.append(("focus", (win_id,)))
        self._require(win_id)
        for wid, win in list(self._windows.items()):
            self._windows[wid] = replace(
                win,
                active=(wid == win_id),
                minimized=False if wid == win_id else win.minimized,
            )

    async def close(self, win_id: str) -> None:
        """Remove `win_id` and record it in `closed_ids`."""
        self.calls.append(("close", (win_id,)))
        self._require(win_id)
        self._windows.pop(win_id)
        self._geoms.pop(win_id, None)
        self.closed_ids.append(win_id)

    async def set_state(
        self,
        win_id: str,
        *,
        minimized: bool | None = None,
        maximized: bool | None = None,
        fullscreen: bool | None = None,
    ) -> None:
        """Update `minimized`, `maximized`, or `fullscreen` flags on `win_id`."""
        self.calls.append(("set_state", (win_id, minimized, maximized, fullscreen)))
        win = self._require(win_id)
        self._windows[win_id] = replace(
            win,
            minimized=win.minimized if minimized is None else minimized,
            maximized=win.maximized if maximized is None else maximized,
            fullscreen=win.fullscreen if fullscreen is None else fullscreen,
        )

    async def tile(self, win_id: str, side: str) -> None:
        """Focus `win_id` and assign the synthetic tile `Geometry` for `side`."""
        norm = normalize_tile_side(side)
        self.calls.append(("tile", (win_id, norm)))
        await self.focus(win_id)
        win = self._require(win_id)
        self._windows[win_id] = replace(win, maximized=False, fullscreen=False)
        self._geoms[win_id] = _TILE_GEOMS[norm]

    async def geometry(self, win_id: str) -> Geometry:
        """Return the stored `Geometry` for `win_id`."""
        self.calls.append(("geometry", (win_id,)))
        self._require(win_id)
        return self._geoms[win_id]

    async def set_geometry(self, win_id: str, g: Geometry) -> None:
        """Replace the stored `Geometry` for `win_id`."""
        self.calls.append(("set_geometry", (win_id, g)))
        self._require(win_id)
        self._geoms[win_id] = g

    async def move_to_desktop(self, win_id: str, desktop: int) -> None:
        """Move `win_id` to 1-based `desktop`, raising `ValueError` if out of range."""
        self.calls.append(("move_to_desktop", (win_id, desktop)))
        win = self._require(win_id)
        if desktop < 1 or desktop > self.desktop_count:
            raise ValueError(
                f"Desktop {desktop} does not exist (only {self.desktop_count} available)"
            )
        self._windows[win_id] = replace(win, desktop=desktop)
