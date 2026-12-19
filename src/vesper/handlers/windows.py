"""Desktop-neutral window management handlers and live `window` slot resolver.

Layer:
    Handlers / Windows. Registers the live `window` slot resolver for the
    router and 10 window handlers (`windows.list`, `window.focus`,
    `window.minimize`, `window.maximize`, `window.fullscreen`,
    `window.restore`, `window.tile`, `window.move_to_desktop`,
    `window.restore_state`, `window.close`) backed by `backends.windows`.

Boundaries:
    - Desktop-neutral: delegates all compositor operations to the
      `WindowManager` protocol in `vesper.backends.base` (except tile-side
      normalisation).
    - Model-facing `args_model` classes and `Handler.description` strings are
      guarded by `tests/test_tool_descriptions_snapshot.py`.
    - Never invoke handlers directly; execute through `Dispatcher.call()`.

Feature flags:
    - Gated by `features.windows` and `needs=("windows",)`.

Concurrency:
    - Async handlers on the daemon's `asyncio` event loop.

Invariants:
    - `windows.list` marks `untrusted_output=True` (window titles are
      untrusted text), so a subsequent non-safe call in the same turn requires
      confirmation.
    - `window.minimize`, `maximize`, `fullscreen`, `restore`, `tile`, and
      `move_to_desktop` are `risk="reversible"` and snapshot prior state and
      geometry into `Inverse("window.restore_state", ...)`.
    - `window.close` is `risk="destructive"` (always confirms via
      `Dispatcher`).
    - `window.restore_state` is `agent_visible=False` (internal undo helper).

Failure modes:
    - `WindowNotFoundError` returns `Result.error_("That window is gone")`.
    - Invalid tile side or desktop index returns `Result.error_(...)`.

Side effects:
    - Mutates live desktop windows via `backends.windows` (KWin D-Bus on KDE).

References:
    - Design v2.0.6 (Window management), Phase 2 Guide v2.0.6 (§6), ADR 0003
      (Follow-up Note).
"""

import contextlib
import re
from typing import Any

from pydantic import BaseModel, Field
from rapidfuzz import fuzz

from ..backends.base import Backends, Geometry, Win, WindowManager, WindowNotFoundError
from ..backends.kde.windows import normalize_tile_side
from ..router.slots import (
    Ambiguous,
    Resolved,
    SlotOutcome,
    SlotRegistry,
    SlotSpec,
    Unresolved,
)
from .ctx import HandlerContext
from .registry import Handler, Registry
from .result import Inverse, Result

_ACTIVE_PHRASES = frozenset(
    {
        "",
        "this",
        "this window",
        "the window",
        "current",
        "current window",
        "active",
        "active window",
        "it",
        "that",
        "that window",
    }
)

_FRIENDLY_APP_NAMES: dict[str, str] = {
    "firefox": "Firefox",
    "firefox_firefox": "Firefox",
    "org.mozilla.firefox": "Firefox",
    "org.kde.konsole": "Konsole",
    "konsole": "Konsole",
    "org.kde.dolphin": "Dolphin",
    "dolphin": "Dolphin",
    "org.kde.kate": "Kate",
    "kate": "Kate",
    "org.gnome.terminal": "Terminal",
    "gnome-terminal": "Terminal",
    "org.gnome.console": "Console",
    "org.gnome.nautilus": "Files",
    "nautilus": "Files",
    "org.gnome.texteditor": "Text Editor",
    "org.gnome.gedit": "gedit",
    "code": "VS Code",
    "code_code": "VS Code",
    "chromium": "Chromium",
    "google-chrome": "Chrome",
    "brave-browser": "Brave",
    "vlc": "VLC",
    "mpv": "mpv",
}

_CATEGORY_ALIASES: dict[str, tuple[str, ...]] = {
    "terminal": (
        "konsole",
        "org.kde.konsole",
        "alacritty",
        "kitty",
        "wezterm",
        "ghostty",
        "foot",
        "gnome-terminal",
        "org.gnome.terminal",
        "org.gnome.console",
        "kgx",
        "terminator",
        "xterm",
    ),
    "browser": (
        "firefox",
        "firefox_firefox",
        "org.mozilla.firefox",
        "chromium",
        "google-chrome",
        "brave-browser",
        "zen",
    ),
    "files": ("dolphin", "org.kde.dolphin", "nautilus", "org.gnome.nautilus", "thunar"),
    "file manager": (
        "dolphin",
        "org.kde.dolphin",
        "nautilus",
        "org.gnome.nautilus",
        "thunar",
    ),
    "editor": (
        "code",
        "code_code",
        "kate",
        "org.kde.kate",
        "org.gnome.texteditor",
        "gedit",
        "org.gnome.gedit",
    ),
    "vscode": ("code", "code_code"),
    "vs code": ("code", "code_code"),
    "visual studio code": ("code", "code_code"),
}


def display_app_name(resource_class: str) -> str:
    """Turn a desktop resourceClass into a clean human-readable app name."""
    raw = resource_class.strip()
    if not raw:
        return "Window"
    low = raw.lower()
    if low in _FRIENDLY_APP_NAMES:
        return _FRIENDLY_APP_NAMES[low]
    base = raw.rsplit(".", 1)[-1]
    parts = base.split("_")
    if len(parts) == 2 and parts[0].lower() == parts[1].lower():
        base = parts[0]
    cleaned = base.replace("_", " ").replace("-", " ").strip()
    return cleaned.title() if cleaned.islower() else cleaned


def _clean_query(raw: str) -> str:
    q = raw.strip().lower()
    q = re.sub(r"^(?:the|my|a|an)\s+", "", q)
    q = re.sub(r"\s+(?:window|one)$", "", q)
    return q.strip()


def _score_window(query: str, win: Win) -> float:
    q = _clean_query(query)
    if not q:
        return 0.0
    app_raw = win.app.strip().lower()
    app_disp = display_app_name(win.app).lower()
    title = win.title.strip().lower()
    combined = f"{app_disp} {title}".strip()

    if q in (app_raw, app_disp, title):
        return 100.0
    alias_targets = _CATEGORY_ALIASES.get(q)
    if alias_targets and (app_raw in alias_targets or app_disp in alias_targets):
        return 100.0

    # Whole-word hit inside title or app (e.g. "budget" in "Budget - Mozilla Firefox")
    word_re = re.compile(rf"\b{re.escape(q)}\b")
    if word_re.search(title) or word_re.search(app_disp) or word_re.search(app_raw):
        return 95.0

    scores = [
        float(fuzz.WRatio(q, app_disp)),
        float(fuzz.WRatio(q, title)),
        float(fuzz.token_set_ratio(q, combined)),
    ]
    return max(scores)


def register_window_slot_resolver(
    slot_registry: SlotRegistry,
    backends: Backends,
    *,
    hi: float = 90.0,
    margin: float = 10.0,
    floor: float = 60.0,
) -> None:
    """Register the live `window` slot resolver against `backends.windows`."""

    async def _resolve_window(raw: str, _spec: SlotSpec) -> SlotOutcome:
        wm = backends.windows
        if wm is None:
            return Unresolved("window management is not supported on this desktop")

        norm = raw.strip().lower()
        if norm in _ACTIVE_PHRASES:
            active = await wm.active()
            if active is None:
                return Unresolved("no active window")
            return Resolved(active.id)

        wins = await wm.list()
        if not wins:
            return Unresolved("no open windows")

        scored = sorted(
            ((_score_window(raw, w), w) for w in wins),
            key=lambda item: (item[0], item[1].active),
            reverse=True,
        )
        above = [(sc, w) for sc, w in scored if sc >= floor]
        if not above:
            return Unresolved(f"no window matching {raw!r}")

        top_score, top_win = above[0]
        if top_score >= hi and (len(above) == 1 or top_score - above[1][0] >= margin):
            return Resolved(top_win.id)

        candidates = [
            {
                "id": w.id,
                "value": w.id,
                "label": f"{display_app_name(w.app)}: {w.title}"
                if w.title
                else display_app_name(w.app),
                "app": display_app_name(w.app),
                "title": w.title,
                "score": round(sc, 1),
            }
            for sc, w in above[:6]
        ]
        return Ambiguous(candidates=candidates, prompt_text="Which window?")

    slot_registry.register("window", _resolve_window)


class _WindowTargetArgs(BaseModel):
    window_id: str | None = Field(
        default=None,
        description="Window ID from windows.list; defaults to active window.",
    )


class _WindowRequiredArgs(BaseModel):
    window_id: str = Field(..., description="Window ID from windows.list.")


class _WindowTileArgs(BaseModel):
    side: str = Field(
        ...,
        description="Tile side or corner: left, right, top, bottom, top-left, top-right, bottom-left, bottom-right.",
    )
    window_id: str | None = Field(
        default=None,
        description="Window ID from windows.list; defaults to active window.",
    )


class _WindowDesktopArgs(BaseModel):
    desktop: int = Field(..., ge=1, description="1-based virtual desktop number.")
    window_id: str | None = Field(
        default=None,
        description="Window ID from windows.list; defaults to active window.",
    )


class _RestoreStateArgs(BaseModel):
    window_id: str
    minimized: bool
    maximized: bool
    fullscreen: bool
    desktop: int
    x: int | None = None
    y: int | None = None
    width: int | None = None
    height: int | None = None


async def _find_target(wm: WindowManager, window_id: str | None) -> Win:
    if window_id is None:
        active = await wm.active()
        if active is None:
            raise WindowNotFoundError("No active window")
        return active
    for win in await wm.list():
        if win.id == window_id:
            return win
    active = await wm.active()
    if active is not None and active.id == window_id:
        return active
    raise WindowNotFoundError("That window is gone")


async def _snapshot(wm: WindowManager, win: Win) -> dict[str, Any]:
    snap: dict[str, Any] = {
        "window_id": win.id,
        "minimized": win.minimized,
        "maximized": win.maximized,
        "fullscreen": win.fullscreen,
        "desktop": win.desktop,
    }
    with contextlib.suppress(Exception):
        g = await wm.geometry(win.id)
        snap.update({"x": g.x, "y": g.y, "width": g.width, "height": g.height})
    return snap


def _label(win: Win) -> str:
    app = display_app_name(win.app)
    return f'{app}: "{win.title}"' if win.title else app


def register_window_handlers(registry: Registry, backends: Backends) -> None:
    """Register all Step 6 window management handlers."""

    def _wm() -> WindowManager:
        assert backends.windows is not None
        return backends.windows

    async def windows_list(_ctx: HandlerContext) -> Result:
        wins = await _wm().list()
        if not wins:
            return Result(ok=True, data={"windows": []}, summary="No open windows.")
        items = [
            {
                "id": w.id,
                "app": display_app_name(w.app),
                "title": w.title,
                "active": w.active,
                "minimized": w.minimized,
                "maximized": w.maximized,
                "fullscreen": w.fullscreen,
                "desktop": w.desktop,
            }
            for w in wins
        ]
        names = [
            f"{it['app']} ({it['title']})" if it["title"] else it["app"]
            for it in items[:8]
        ]
        more = f" and {len(items) - 8} more" if len(items) > 8 else ""
        return Result(
            ok=True,
            data={"windows": items},
            summary=f"Open windows: {', '.join(names)}{more}.",
        )

    async def window_focus(_ctx: HandlerContext, window_id: str) -> Result:
        wm = _wm()
        try:
            win = await _find_target(wm, window_id)
            await wm.focus(win.id)
        except WindowNotFoundError:
            return Result.error_("That window is gone")
        return Result(
            ok=True,
            data={"window_id": win.id},
            summary=f"Switched to {_label(win)}.",
        )

    async def window_minimize(
        _ctx: HandlerContext, window_id: str | None = None
    ) -> Result:
        wm = _wm()
        try:
            win = await _find_target(wm, window_id)
            snap = await _snapshot(wm, win)
            await wm.set_state(win.id, minimized=True)
        except WindowNotFoundError:
            return Result.error_("That window is gone")
        return Result(
            ok=True,
            data={"window_id": win.id},
            summary=f"Minimized {_label(win)}.",
            inverse=Inverse("window.restore_state", snap),
        )

    async def window_maximize(
        _ctx: HandlerContext, window_id: str | None = None
    ) -> Result:
        wm = _wm()
        try:
            win = await _find_target(wm, window_id)
            snap = await _snapshot(wm, win)
            await wm.set_state(
                win.id, minimized=False, maximized=True, fullscreen=False
            )
        except WindowNotFoundError:
            return Result.error_("That window is gone")
        return Result(
            ok=True,
            data={"window_id": win.id},
            summary=f"Maximized {_label(win)}.",
            inverse=Inverse("window.restore_state", snap),
        )

    async def window_fullscreen(
        _ctx: HandlerContext, window_id: str | None = None
    ) -> Result:
        wm = _wm()
        try:
            win = await _find_target(wm, window_id)
            snap = await _snapshot(wm, win)
            await wm.set_state(win.id, minimized=False, fullscreen=True)
        except WindowNotFoundError:
            return Result.error_("That window is gone")
        return Result(
            ok=True,
            data={"window_id": win.id},
            summary=f"Full-screened {_label(win)}.",
            inverse=Inverse("window.restore_state", snap),
        )

    async def window_restore(
        _ctx: HandlerContext, window_id: str | None = None
    ) -> Result:
        wm = _wm()
        try:
            win = await _find_target(wm, window_id)
            snap = await _snapshot(wm, win)
            await wm.set_state(
                win.id, minimized=False, maximized=False, fullscreen=False
            )
        except WindowNotFoundError:
            return Result.error_("That window is gone")
        return Result(
            ok=True,
            data={"window_id": win.id},
            summary=f"Restored {_label(win)}.",
            inverse=Inverse("window.restore_state", snap),
        )

    async def window_tile(
        _ctx: HandlerContext, side: str, window_id: str | None = None
    ) -> Result:
        try:
            norm_side = normalize_tile_side(side)
        except ValueError as exc:
            return Result.error_(str(exc))
        wm = _wm()
        try:
            win = await _find_target(wm, window_id)
            snap = await _snapshot(wm, win)
            await wm.tile(win.id, norm_side)
        except WindowNotFoundError:
            return Result.error_("That window is gone")
        spoken_side = norm_side.replace("-", " ")
        return Result(
            ok=True,
            data={"window_id": win.id, "side": norm_side},
            summary=f"Tiled {_label(win)} {spoken_side}.",
            inverse=Inverse("window.restore_state", snap),
        )

    async def window_move_to_desktop(
        _ctx: HandlerContext, desktop: int, window_id: str | None = None
    ) -> Result:
        wm = _wm()
        try:
            win = await _find_target(wm, window_id)
            snap = await _snapshot(wm, win)
            await wm.move_to_desktop(win.id, desktop)
        except WindowNotFoundError:
            return Result.error_("That window is gone")
        except ValueError as exc:
            return Result.error_(str(exc))
        return Result(
            ok=True,
            data={"window_id": win.id, "desktop": desktop},
            summary=f"Moved {_label(win)} to desktop {desktop}.",
            inverse=Inverse("window.restore_state", snap),
        )

    async def window_restore_state(
        _ctx: HandlerContext,
        window_id: str,
        minimized: bool,
        maximized: bool,
        fullscreen: bool,
        desktop: int,
        x: int | None = None,
        y: int | None = None,
        width: int | None = None,
        height: int | None = None,
    ) -> Result:
        wm = _wm()
        try:
            win = await _find_target(wm, window_id)
            if win.desktop != desktop:
                await wm.move_to_desktop(win.id, desktop)
            await wm.set_state(
                win.id,
                minimized=minimized,
                maximized=maximized,
                fullscreen=fullscreen,
            )
            if (
                not minimized
                and not maximized
                and not fullscreen
                and x is not None
                and y is not None
                and width is not None
                and height is not None
            ):
                await wm.set_geometry(
                    win.id, Geometry(x=x, y=y, width=width, height=height)
                )
        except WindowNotFoundError:
            return Result.error_("That window is gone")
        except ValueError as exc:
            return Result.error_(str(exc))
        return Result(
            ok=True,
            data={"window_id": window_id},
            summary=f"Restored {_label(win)} to its previous state.",
        )

    async def _describe_close(args: dict[str, Any]) -> str:
        wm = backends.windows
        wid = args.get("window_id")
        if wm is not None:
            try:
                win = await _find_target(wm, wid)
                return f"Close {_label(win)}?"
            except WindowNotFoundError:
                pass
        return f"Close window {wid}?" if wid else "Close the active window?"

    async def window_close(
        _ctx: HandlerContext, window_id: str | None = None
    ) -> Result:
        wm = _wm()
        try:
            win = await _find_target(wm, window_id)
            await wm.close(win.id)
        except WindowNotFoundError:
            return Result.error_("That window is gone")
        return Result(
            ok=True,
            data={"window_id": win.id},
            summary=f"Closed {_label(win)}.",
        )

    registry.register(
        Handler(
            id="windows.list",
            risk="safe",
            read_only=True,
            untrusted_output=True,
            agent_visible=True,
            needs=("windows",),
            description="List currently open desktop windows (ids, apps, titles, states).",
            run=windows_list,
        )
    )
    registry.register(
        Handler(
            id="window.focus",
            risk="safe",
            read_only=False,
            agent_visible=True,
            needs=("windows",),
            description="Focus (switch to) an open window by window_id.",
            args_model=_WindowRequiredArgs,
            run=window_focus,
        )
    )
    registry.register(
        Handler(
            id="window.minimize",
            risk="reversible",
            read_only=False,
            agent_visible=True,
            needs=("windows",),
            description="Minimize a window (defaults to the active window).",
            args_model=_WindowTargetArgs,
            run=window_minimize,
        )
    )
    registry.register(
        Handler(
            id="window.maximize",
            risk="reversible",
            read_only=False,
            agent_visible=True,
            needs=("windows",),
            description="Maximize a window (defaults to the active window).",
            args_model=_WindowTargetArgs,
            run=window_maximize,
        )
    )
    registry.register(
        Handler(
            id="window.fullscreen",
            risk="reversible",
            read_only=False,
            agent_visible=True,
            needs=("windows",),
            description="Make a window fullscreen (defaults to the active window).",
            args_model=_WindowTargetArgs,
            run=window_fullscreen,
        )
    )
    registry.register(
        Handler(
            id="window.restore",
            risk="reversible",
            read_only=False,
            agent_visible=True,
            needs=("windows",),
            description="Restore a minimized, maximized, or fullscreen window.",
            args_model=_WindowTargetArgs,
            run=window_restore,
        )
    )
    registry.register(
        Handler(
            id="window.tile",
            risk="reversible",
            read_only=False,
            agent_visible=True,
            needs=("windows",),
            description="Snap/tile a window to left, right, top, bottom, or a corner.",
            args_model=_WindowTileArgs,
            run=window_tile,
        )
    )
    registry.register(
        Handler(
            id="window.move_to_desktop",
            risk="reversible",
            read_only=False,
            agent_visible=True,
            needs=("windows",),
            description="Move a window to a 1-based virtual desktop number.",
            args_model=_WindowDesktopArgs,
            run=window_move_to_desktop,
        )
    )
    registry.register(
        Handler(
            id="window.restore_state",
            risk="reversible",
            read_only=False,
            agent_visible=False,
            needs=("windows",),
            description="Internal undo helper restoring prior window state and geometry.",
            args_model=_RestoreStateArgs,
            run=window_restore_state,
        )
    )
    registry.register(
        Handler(
            id="window.close",
            risk="destructive",
            read_only=False,
            agent_visible=True,
            needs=("windows",),
            description="Close a window (always asks for confirmation).",
            args_model=_WindowTargetArgs,
            describe=_describe_close,
            run=window_close,
        )
    )
