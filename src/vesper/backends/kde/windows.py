"""KDE Plasma 6 Wayland `WindowManager` via KWin D-Bus scripting and `dbus-fast`.

Layer:
    Backends / KDE. Implements `WindowManager` by loading short ephemeral
    KWin JavaScript snippets through `org.kde.KWin /Scripting`, receiving
    JSON replies on `org.vesper.Bridge /Bridge` (`Reply`), and invoking
    `org.kde.kglobalaccel /component/kwin` shortcuts for quick tiling.

Boundaries:
    - Compositor operations only; confirmation for `window.close` and undo
      snapshots live in `handlers/windows.py` and `Dispatcher`.

Feature flags:
    - Active on KDE when `features.windows` is enabled.

Concurrency:
    - Async-only on the daemon's `asyncio` event loop. Lazy D-Bus connection
      setup is serialised by `self._lock`; concurrent `_run_js()` calls
      correlate replies via per-request UUID futures.

Invariants:
    - Always unloads the temporary KWin script and deletes the temporary
      `.js` file in `finally`.
    - Enforces `timeout_s` (default `3.0` s) per KWin script round-trip.
    - Translates `"NOT_FOUND"` KWin replies into `WindowNotFoundError` and
      out-of-range virtual desktop indices into `ValueError`.

Failure modes:
    - D-Bus disconnects, KWin script rejection, or timeouts raise
      `RuntimeError` or `TimeoutError`; `aclose()` disconnects cleanly on
      daemon shutdown.

Side effects:
    - Connects to the user session D-Bus, claims `org.vesper.Bridge` (or
      falls back to its unique bus name), writes/unlinks temporary `.js`
      files, and mutates KWin window state.

References:
    - Phase 2 Guide v2.0.6 (§6), ADR 0003 (Follow-up Note: 3–7 ms p95 on
      Plasma 6 Wayland).
"""

import asyncio
import contextlib
import json
import logging
import tempfile
import uuid
from pathlib import Path
from typing import Any

from dbus_fast.aio import MessageBus
from dbus_fast.constants import RequestNameReply
from dbus_fast.service import ServiceInterface, method

from ..base import Geometry, Win, WindowNotFoundError

log = logging.getLogger(__name__)

BRIDGE_BUS_NAME = "org.vesper.Bridge"
BRIDGE_PATH = "/Bridge"
BRIDGE_IFACE = "org.vesper.Bridge"

_KWIN_SCRIPT_INTROSPECT_XML = """
<!DOCTYPE node PUBLIC "-//freedesktop//DTD D-BUS Object Introspection 1.0//EN"
"http://www.freedesktop.org/standards/dbus/1.0/introspect.dtd">
<node>
  <interface name="org.kde.kwin.Script">
    <method name="run"/>
    <method name="stop"/>
  </interface>
</node>
"""

TILE_SHORTCUTS: dict[str, str] = {
    "left": "Window Quick Tile Left",
    "right": "Window Quick Tile Right",
    "top": "Window Quick Tile Top",
    "bottom": "Window Quick Tile Bottom",
    "top-left": "Window Quick Tile Top Left",
    "top-right": "Window Quick Tile Top Right",
    "bottom-left": "Window Quick Tile Bottom Left",
    "bottom-right": "Window Quick Tile Bottom Right",
}


def normalize_tile_side(side: str) -> str:
    """Normalize spoken/hyphenated tile side names (e.g. 'top left' -> 'top-left')."""
    key = "-".join(side.strip().lower().replace("_", " ").split())
    if key not in TILE_SHORTCUTS:
        raise ValueError(f"Unsupported tile side: {side!r}")
    return key


class _BridgeInterface(ServiceInterface):
    """D-Bus callback receiver for KWin JS `callDBus(...)` replies."""

    def __init__(self) -> None:
        super().__init__(BRIDGE_IFACE)
        self.pending: dict[str, asyncio.Future[str]] = {}

    @method()
    def Reply(self, req_id: "s", payload: "s") -> "":  # noqa: F821
        fut = self.pending.pop(req_id, None)
        if fut is not None and not fut.done():
            fut.set_result(payload)


def _win_from_dict(d: dict[str, Any]) -> Win:
    desktops = d.get("desktops") or []
    desktop = int(desktops[0]) if desktops else 1
    return Win(
        id=str(d["id"]),
        title=str(d.get("caption", "")),
        app=str(d.get("resourceClass", "")),
        active=bool(d.get("active", False)),
        minimized=bool(d.get("minimized", False)),
        maximized=bool(d.get("maximized", False)),
        fullscreen=bool(d.get("fullScreen", False)),
        desktop=desktop,
    )


class KWinWindowManager:
    """Production KDE Plasma 6 window manager backed by KWin scripting over D-Bus."""

    def __init__(self, *, timeout_s: float = 3.0) -> None:
        """Initialise the KWin manager with a per-script D-Bus reply `timeout_s` (seconds)."""
        self._timeout_s = timeout_s
        self._bus: MessageBus | None = None
        self._bridge: _BridgeInterface | None = None
        self._dest_name: str | None = None
        self._scripting: Any = None
        self._kglobalaccel: Any = None
        self._lock = asyncio.Lock()

    async def _ensure_connected(self) -> None:
        if self._bus is not None and self._bus.connected:
            return
        async with self._lock:
            if self._bus is not None and self._bus.connected:
                return
            bus = await MessageBus().connect()
            bridge = _BridgeInterface()
            bus.export(BRIDGE_PATH, bridge)
            dest = bus.unique_name
            try:
                reply = await bus.request_name(BRIDGE_BUS_NAME)
                if reply in (
                    RequestNameReply.PRIMARY_OWNER,
                    RequestNameReply.ALREADY_OWNER,
                ):
                    dest = BRIDGE_BUS_NAME
            except Exception:  # noqa: BLE001
                # Fall back to unique bus name if another Vesper process owns org.vesper.Bridge.
                log.debug(
                    "could not claim %s; using unique name %s", BRIDGE_BUS_NAME, dest
                )

            kwin_intro = await bus.introspect("org.kde.KWin", "/Scripting")
            kwin_obj = bus.get_proxy_object("org.kde.KWin", "/Scripting", kwin_intro)
            scripting = kwin_obj.get_interface("org.kde.kwin.Scripting")

            accel_intro = await bus.introspect(
                "org.kde.kglobalaccel", "/component/kwin"
            )
            accel_obj = bus.get_proxy_object(
                "org.kde.kglobalaccel", "/component/kwin", accel_intro
            )
            kglobalaccel = accel_obj.get_interface("org.kde.kglobalaccel.Component")

            self._bus = bus
            self._bridge = bridge
            self._dest_name = dest
            self._scripting = scripting
            self._kglobalaccel = kglobalaccel

    async def aclose(self) -> None:
        """Disconnect the session D-Bus connection cleanly."""
        if self._bus is not None:
            with contextlib.suppress(Exception):
                self._bus.disconnect()
        self._bus = None
        self._bridge = None
        self._dest_name = None
        self._scripting = None
        self._kglobalaccel = None

    async def _run_js(self, body_js: str) -> dict[str, Any]:
        """Load, execute, and unload a short KWin JS snippet; return parsed JSON reply."""
        await self._ensure_connected()
        assert self._bus is not None
        assert self._bridge is not None
        assert self._dest_name is not None
        assert self._scripting is not None

        req_id = uuid.uuid4().hex
        fut: asyncio.Future[str] = asyncio.get_running_loop().create_future()
        self._bridge.pending[req_id] = fut

        dest_lit = json.dumps(self._dest_name)
        path_lit = json.dumps(BRIDGE_PATH)
        iface_lit = json.dumps(BRIDGE_IFACE)
        req_lit = json.dumps(req_id)

        full_js = (
            "(function() {\n"
            "  function _reply(obj) {\n"
            f'    callDBus({dest_lit}, {path_lit}, {iface_lit}, "Reply", {req_lit}, JSON.stringify(obj));\n'
            "  }\n"
            "  try {\n"
            f"{body_js}\n"
            "  } catch (e) {\n"
            "    _reply({ok: false, error: String(e)});\n"
            "  }\n"
            "})();\n"
        )

        with tempfile.NamedTemporaryFile(
            "w", prefix="vesper_kwin_", suffix=".js", delete=False, encoding="utf-8"
        ) as f:
            f.write(full_js)
            script_path = f.name

        script_name = f"vesper_wm_{req_id[:12]}"
        try:
            sid = await self._scripting.call_load_script(script_path, script_name)
            if sid < 0:
                raise RuntimeError("KWin loadScript rejected script")
            s_obj = self._bus.get_proxy_object(
                "org.kde.KWin",
                f"/Scripting/Script{sid}",
                _KWIN_SCRIPT_INTROSPECT_XML,
            )
            s_iface = s_obj.get_interface("org.kde.kwin.Script")
            await s_iface.call_run()
            raw = await asyncio.wait_for(fut, timeout=self._timeout_s)
        finally:
            self._bridge.pending.pop(req_id, None)
            with contextlib.suppress(Exception):
                await self._scripting.call_unload_script(script_name)
            Path(script_path).unlink(missing_ok=True)

        data: dict[str, Any] = json.loads(raw)
        if not data.get("ok", False):
            err = str(data.get("error", "KWin script error"))
            if err == "NOT_FOUND":
                raise WindowNotFoundError("That window is gone")
            raise RuntimeError(err)
        return data

    async def list(self) -> list[Win]:
        """List all normal open KWin windows (excluding special and `skipTaskbar` windows)."""
        body = """
        var active = workspace.activeWindow;
        var activeId = active ? String(active.internalId) : null;
        var desktops = workspace.desktops || [];
        var desktopIdx = {};
        for (var d = 0; d < desktops.length; d++) {
            desktopIdx[String(desktops[d].id)] = d + 1;
        }
        var out = [];
        var list = workspace.windowList();
        for (var i = 0; i < list.length; i++) {
            var w = list[i];
            if (w.specialWindow || w.skipTaskbar || !w.normalWindow) continue;
            var wDesktops = [];
            if (w.desktops) {
                for (var j = 0; j < w.desktops.length; j++) {
                    var did = String(w.desktops[j].id);
                    wDesktops.push(desktopIdx[did] || (j + 1));
                }
            }
            out.push({
                id: String(w.internalId),
                caption: String(w.caption || ""),
                resourceClass: String(w.resourceClass || ""),
                active: activeId !== null && String(w.internalId) === activeId,
                minimized: Boolean(w.minimized),
                maximized: Number(w.maximizeMode || 0) === 3,
                fullScreen: Boolean(w.fullScreen),
                desktops: wDesktops,
            });
        }
        _reply({ok: true, windows: out});
        """
        data = await self._run_js(body)
        return [_win_from_dict(item) for item in data.get("windows", [])]

    async def active(self) -> Win | None:
        """Return the currently active KWin window, or `None`."""
        body = """
        var w = workspace.activeWindow;
        if (!w) {
            _reply({ok: true, window: null});
            return;
        }
        var desktops = workspace.desktops || [];
        var desktopIdx = {};
        for (var d = 0; d < desktops.length; d++) {
            desktopIdx[String(desktops[d].id)] = d + 1;
        }
        var wDesktops = [];
        if (w.desktops) {
            for (var j = 0; j < w.desktops.length; j++) {
                var did = String(w.desktops[j].id);
                wDesktops.push(desktopIdx[did] || (j + 1));
            }
        }
        _reply({
            ok: true,
            window: {
                id: String(w.internalId),
                caption: String(w.caption || ""),
                resourceClass: String(w.resourceClass || ""),
                active: true,
                minimized: Boolean(w.minimized),
                maximized: Number(w.maximizeMode || 0) === 3,
                fullScreen: Boolean(w.fullScreen),
                desktops: wDesktops,
            }
        });
        """
        data = await self._run_js(body)
        raw = data.get("window")
        return _win_from_dict(raw) if raw else None

    async def focus(self, win_id: str) -> None:
        """Unminimise (if needed) and activate `win_id` in KWin."""
        wid = json.dumps(win_id)
        body = f"""
        var list = workspace.windowList();
        var target = null;
        for (var i = 0; i < list.length; i++) {{
            if (String(list[i].internalId) === {wid}) {{ target = list[i]; break; }}
        }}
        if (!target) {{ _reply({{ok: false, error: "NOT_FOUND"}}); return; }}
        if (target.minimized) target.minimized = false;
        workspace.activeWindow = target;
        _reply({{ok: true}});
        """
        await self._run_js(body)

    async def close(self, win_id: str) -> None:
        """Request KWin to close `win_id`."""
        wid = json.dumps(win_id)
        body = f"""
        var list = workspace.windowList();
        var target = null;
        for (var i = 0; i < list.length; i++) {{
            if (String(list[i].internalId) === {wid}) {{ target = list[i]; break; }}
        }}
        if (!target) {{ _reply({{ok: false, error: "NOT_FOUND"}}); return; }}
        target.closeWindow();
        _reply({{ok: true}});
        """
        await self._run_js(body)

    async def set_state(
        self,
        win_id: str,
        *,
        minimized: bool | None = None,
        maximized: bool | None = None,
        fullscreen: bool | None = None,
    ) -> None:
        """Apply any non-`None` state flags (`fullscreen`, `maximized`, `minimized`) to `win_id`."""
        wid = json.dumps(win_id)
        min_lit = "null" if minimized is None else ("true" if minimized else "false")
        max_lit = "null" if maximized is None else ("true" if maximized else "false")
        fs_lit = "null" if fullscreen is None else ("true" if fullscreen else "false")
        body = f"""
        var list = workspace.windowList();
        var target = null;
        for (var i = 0; i < list.length; i++) {{
            if (String(list[i].internalId) === {wid}) {{ target = list[i]; break; }}
        }}
        if (!target) {{ _reply({{ok: false, error: "NOT_FOUND"}}); return; }}
        var minVal = {min_lit};
        var maxVal = {max_lit};
        var fsVal = {fs_lit};
        if (fsVal !== null) target.fullScreen = fsVal;
        if (maxVal !== null) target.setMaximize(maxVal, maxVal);
        if (minVal !== null) target.minimized = minVal;
        if (minVal === false) workspace.activeWindow = target;
        _reply({{ok: true}});
        """
        await self._run_js(body)

    async def tile(self, win_id: str, side: str) -> None:
        """Focus `win_id` and invoke KWin's `kglobalaccel` quick-tile shortcut for `side`."""
        norm_side = normalize_tile_side(side)
        shortcut = TILE_SHORTCUTS[norm_side]
        await self.focus(win_id)
        await self._ensure_connected()
        assert self._kglobalaccel is not None
        await self._kglobalaccel.call_invoke_shortcut(shortcut)

    async def geometry(self, win_id: str) -> Geometry:
        """Read `frameGeometry` for `win_id` in compositor pixels."""
        wid = json.dumps(win_id)
        body = f"""
        var list = workspace.windowList();
        var target = null;
        for (var i = 0; i < list.length; i++) {{
            if (String(list[i].internalId) === {wid}) {{ target = list[i]; break; }}
        }}
        if (!target) {{ _reply({{ok: false, error: "NOT_FOUND"}}); return; }}
        var fg = target.frameGeometry;
        _reply({{
            ok: true,
            x: Math.round(fg.x),
            y: Math.round(fg.y),
            width: Math.round(fg.width),
            height: Math.round(fg.height),
        }});
        """
        data = await self._run_js(body)
        return Geometry(
            x=int(data["x"]),
            y=int(data["y"]),
            width=int(data["width"]),
            height=int(data["height"]),
        )

    async def set_geometry(self, win_id: str, g: Geometry) -> None:
        """Set `frameGeometry` on `win_id` in compositor pixels."""
        wid = json.dumps(win_id)
        body = f"""
        var list = workspace.windowList();
        var target = null;
        for (var i = 0; i < list.length; i++) {{
            if (String(list[i].internalId) === {wid}) {{ target = list[i]; break; }}
        }}
        if (!target) {{ _reply({{ok: false, error: "NOT_FOUND"}}); return; }}
        target.frameGeometry = {{
            x: {int(g.x)},
            y: {int(g.y)},
            width: {int(g.width)},
            height: {int(g.height)},
        }};
        _reply({{ok: true}});
        """
        await self._run_js(body)

    async def move_to_desktop(self, win_id: str, desktop: int) -> None:
        """Move `win_id` to 1-based virtual `desktop`, raising `ValueError` if out of range."""
        if desktop < 1:
            raise ValueError("Desktop number must be at least 1")
        wid = json.dumps(win_id)
        body = f"""
        var list = workspace.windowList();
        var target = null;
        for (var i = 0; i < list.length; i++) {{
            if (String(list[i].internalId) === {wid}) {{ target = list[i]; break; }}
        }}
        if (!target) {{ _reply({{ok: false, error: "NOT_FOUND"}}); return; }}
        var desktops = workspace.desktops || [];
        var idx = {int(desktop) - 1};
        if (idx < 0 || idx >= desktops.length) {{
            _reply({{ok: false, error: "DESKTOP_OUT_OF_RANGE:" + desktops.length}});
            return;
        }}
        target.desktops = [desktops[idx]];
        _reply({{ok: true}});
        """
        try:
            await self._run_js(body)
        except RuntimeError as exc:
            msg = str(exc)
            if msg.startswith("DESKTOP_OUT_OF_RANGE:"):
                count = msg.split(":", 1)[1]
                raise ValueError(
                    f"Desktop {desktop} does not exist (only {count} available)"
                ) from exc
            raise
