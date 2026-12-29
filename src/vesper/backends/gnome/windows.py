"""GNOME Shell Wayland/X11 `WindowManager` via Window Calls D-Bus extension + Shell `Eval` fallback.

Layer:
    Backends / GNOME. Production `WindowManager` implementation talking to
    GNOME Shell over the session D-Bus via `dbus_fast`.

Boundaries:
    - Compositor window operations only; window fuzzy matching, `saw_untrusted`
      tainting, confirmation prompts, and undo inverses live in
      `handlers/windows.py` and `Dispatcher`.

Feature flags:
    - Active on GNOME when `features.windows` is enabled.

Concurrency:
    - Maintains a lazy session-bus `MessageBus` protected by an
      `asyncio.Lock`; every D-Bus call is bounded by `timeout_s` (default
      `3.0` s).

Invariants:
    - Prefers `org.gnome.Shell.Extensions.Windows` (the Wayland-safe "Window
      Calls" GNOME Shell extension) so stock GNOME Wayland sessions require no
      unsafe mode.
    - Falls back automatically to `org.gnome.Shell.Eval` (`Meta.Window` GJS
      snippets) when the Window Calls extension is absent and `Eval` is
      permitted.
    - Translates GNOME's 0-based workspace indices to Vesper's 1-based virtual
      desktop numbers.
    - Missing or non-integer window IDs raise `WindowNotFoundError`.

Failure modes:
    - Missing window IDs raise `WindowNotFoundError("That window is gone")`.
    - Invalid tile sides or out-of-range virtual desktops raise `ValueError`.
    - Unavailable GNOME Shell D-Bus interfaces or timeouts raise
      `RuntimeError` / `TimeoutError`.

Side effects:
    - Connects to the user session D-Bus and queries or mutates Mutter windows
      in GNOME Shell.

References:
    - Phase 2 Guide v2.0.6 (§6), ADR 0003.
"""

import asyncio
import contextlib
import json
import logging
import shutil
from typing import Any

from dbus_fast import Message, MessageType
from dbus_fast.aio import MessageBus

from ...handlers.proc import run_cmd
from ..base import Geometry, Win, WindowNotFoundError, normalize_tile_side

log = logging.getLogger(__name__)

_SHELL_DEST = "org.gnome.Shell"
_SHELL_PATH = "/org/gnome/Shell"
_SHELL_IFACE = "org.gnome.Shell"

_WC_PATH = "/org/gnome/Shell/Extensions/Windows"
_WC_IFACE = "org.gnome.Shell.Extensions.Windows"

_MUTTER_DISPLAY_DEST = "org.gnome.Mutter.DisplayConfig"
_MUTTER_DISPLAY_PATH = "/org/gnome/Mutter/DisplayConfig"
_MUTTER_DISPLAY_IFACE = "org.gnome.Mutter.DisplayConfig"

# Standard GNOME Shell top-bar height in logical pixels on the primary monitor.
_GNOME_TOP_BAR_PX = 32


def _tile_geometry_for_area(area: Geometry, side: str) -> Geometry:
    """Compute half- or quarter-screen tile `Geometry` inside `area` for `side`."""
    norm = normalize_tile_side(side)
    half_w = area.width // 2
    rem_w = area.width - half_w
    half_h = area.height // 2
    rem_h = area.height - half_h
    mapping: dict[str, Geometry] = {
        "left": Geometry(area.x, area.y, half_w, area.height),
        "right": Geometry(area.x + half_w, area.y, rem_w, area.height),
        "top": Geometry(area.x, area.y, area.width, half_h),
        "bottom": Geometry(area.x, area.y + half_h, area.width, rem_h),
        "top-left": Geometry(area.x, area.y, half_w, half_h),
        "top-right": Geometry(area.x + half_w, area.y, rem_w, half_h),
        "bottom-left": Geometry(area.x, area.y + half_h, half_w, rem_h),
        "bottom-right": Geometry(area.x + half_w, area.y + half_h, rem_w, rem_h),
    }
    return mapping[norm]


def _parse_mutter_logical_workareas(
    monitors: list[Any], logical_monitors: list[Any]
) -> list[tuple[Geometry, bool]]:
    """Parse `(workarea_geometry, is_primary)` from `Mutter.DisplayConfig.GetCurrentState`."""
    cur_modes: dict[str, tuple[int, int]] = {}
    for mon in monitors:
        if not isinstance(mon, (list, tuple)) or len(mon) < 2:
            continue
        conn_info, modes = mon[0], mon[1]
        if not conn_info:
            continue
        connector = str(conn_info[0])
        for mode in modes or []:
            if not isinstance(mode, (list, tuple)) or len(mode) < 7:
                continue
            mw, mh, mprops = int(mode[1]), int(mode[2]), mode[6]
            if isinstance(mprops, dict):
                is_cur = mprops.get("is-current")
                if is_cur is not None and bool(getattr(is_cur, "value", is_cur)):
                    cur_modes[connector] = (mw, mh)
                    break

    areas: list[tuple[Geometry, bool]] = []
    for lm in logical_monitors:
        if not isinstance(lm, (list, tuple)) or len(lm) < 6:
            continue
        lx, ly = int(lm[0]), int(lm[1])
        scale = float(lm[2]) if float(lm[2]) > 0 else 1.0
        transform = int(lm[3])
        primary = bool(lm[4])
        lm_mons = lm[5] or []
        if not lm_mons or not lm_mons[0]:
            continue
        connector = str(lm_mons[0][0])
        mw, mh = cur_modes.get(connector, (0, 0))
        if mw <= 0 or mh <= 0:
            continue
        # Odd Mutter transforms (90° / 270°, normal or flipped) swap width and height.
        if transform % 2 == 1:
            mw, mh = mh, mw
        lw = max(1, round(mw / scale))
        lh = max(1, round(mh / scale))
        if primary and lh > _GNOME_TOP_BAR_PX:
            geom = Geometry(lx, ly + _GNOME_TOP_BAR_PX, lw, lh - _GNOME_TOP_BAR_PX)
        else:
            geom = Geometry(lx, ly, lw, lh)
        areas.append((geom, primary))
    return areas


def _win_from_gnome_dict(d: dict[str, Any]) -> Win:
    """Convert a Window Calls or GNOME Shell `Eval` window payload into a `Win`."""
    workspace_raw = d.get("workspace", 0)
    # GNOME Shell workspaces are 0-indexed; Vesper exposes 1-based desktop indices.
    if d.get("_one_based_desktop"):
        desktop = max(1, int(workspace_raw))
    else:
        desktop = int(workspace_raw) + 1 if int(workspace_raw) >= 0 else 1

    maximized_raw = d.get("maximized", False)
    if isinstance(maximized_raw, bool):
        maximized = maximized_raw
    else:
        # Meta.MaximizeFlags: HORIZONTAL=1, VERTICAL=2, BOTH=3.
        maximized = int(maximized_raw) == 3

    return Win(
        id=str(d["id"]),
        title=str(d.get("title", "")),
        app=str(d.get("wm_class") or d.get("wm_class_instance") or ""),
        active=bool(d.get("focus", d.get("active", False))),
        minimized=bool(d.get("minimized", False)),
        maximized=maximized,
        fullscreen=bool(d.get("fullscreen", False)),
        desktop=desktop,
    )


def _parse_win_id(win_id: str) -> int:
    """Parse Mutter's unsigned integer window ID from `win_id`, raising `WindowNotFoundError` if invalid."""
    try:
        val = int(win_id)
    except (TypeError, ValueError) as exc:
        raise WindowNotFoundError("That window is gone") from exc
    if val < 0:
        raise WindowNotFoundError("That window is gone")
    return val


class GnomeWindowManager:
    """Production GNOME Shell window manager using Window Calls D-Bus with Shell `Eval` fallback."""

    def __init__(
        self,
        *,
        timeout_s: float = 3.0,
        bus: MessageBus | None = None,
    ) -> None:
        """Initialise the GNOME window manager with D-Bus call `timeout_s` (seconds) and optional test `bus`."""
        self._timeout_s = timeout_s
        self._bus: MessageBus | None = bus
        self._owns_bus = bus is None
        self._lock = asyncio.Lock()

    async def _ensure_connected(self) -> MessageBus:
        """Lazily open and return the session `MessageBus` connection."""
        if self._bus is not None and getattr(self._bus, "connected", True):
            return self._bus
        async with self._lock:
            if self._bus is not None and getattr(self._bus, "connected", True):
                return self._bus
            self._bus = await asyncio.wait_for(
                MessageBus().connect(), timeout=self._timeout_s
            )
            self._owns_bus = True
            return self._bus

    async def aclose(self) -> None:
        """Disconnect the owned session D-Bus connection cleanly."""
        if self._bus is not None and self._owns_bus:
            with contextlib.suppress(Exception):
                self._bus.disconnect()
        self._bus = None

    async def _call_wc(
        self,
        member: str,
        signature: str = "",
        body: list[Any] | None = None,
    ) -> Message | None:
        """Invoke `member` on `org.gnome.Shell.Extensions.Windows`; return `None` if extension is absent."""
        bus = await self._ensure_connected()
        msg = Message(
            destination=_SHELL_DEST,
            path=_WC_PATH,
            interface=_WC_IFACE,
            member=member,
            signature=signature,
            body=body or [],
        )
        reply = await asyncio.wait_for(bus.call(msg), timeout=self._timeout_s)
        if reply.message_type == MessageType.ERROR:
            err_name = str(getattr(reply, "error_name", "") or "")
            err_text = str(reply.body[0]) if reply.body else err_name
            lower = f"{err_name} {err_text}".lower()
            if "not found" in lower or "no window" in lower:
                raise WindowNotFoundError("That window is gone")
            if (
                "unknownobject" in lower
                or "unknowninterface" in lower
                or "unknownmethod" in lower
                or "no such" in lower
                or "serviceunknown" in lower
            ):
                return None
            raise RuntimeError(err_text or f"GNOME Window Calls {member} failed")
        return reply

    async def _eval_js(self, body_js: str) -> dict[str, Any]:
        """Execute a GJS snippet via `org.gnome.Shell.Eval` and return the parsed JSON dictionary."""
        bus = await self._ensure_connected()
        wrapped = (
            "(function() {\n"
            "  try {\n"
            f"{body_js}\n"
            "  } catch (e) {\n"
            "    return JSON.stringify({ok: false, error: String(e)});\n"
            "  }\n"
            "})()"
        )
        reply = await asyncio.wait_for(
            bus.call(
                Message(
                    destination=_SHELL_DEST,
                    path=_SHELL_PATH,
                    interface=_SHELL_IFACE,
                    member="Eval",
                    signature="s",
                    body=[wrapped],
                )
            ),
            timeout=self._timeout_s,
        )
        if reply.message_type == MessageType.ERROR:
            err_text = str(reply.body[0]) if reply.body else "GNOME Shell Eval failed"
            raise RuntimeError(err_text)
        if not reply.body or not bool(reply.body[0]):
            detail = str(reply.body[1]) if len(reply.body) > 1 else ""
            raise RuntimeError(
                detail
                or "GNOME Shell Eval is unavailable (install Window Calls extension or enable unsafe mode)"
            )
        raw = str(reply.body[1]) if len(reply.body) > 1 else "{}"
        data: dict[str, Any] = json.loads(raw)
        if not data.get("ok", False):
            err = str(data.get("error", "GNOME Shell script error"))
            if err == "NOT_FOUND":
                raise WindowNotFoundError("That window is gone")
            raise RuntimeError(err)
        return data

    async def _wc_details(self, wid: int) -> dict[str, Any] | None:
        """Fetch parsed `Details(wid)` JSON from Window Calls, or `None` if the extension is absent."""
        reply = await self._call_wc("Details", "u", [wid])
        if reply is None:
            return None
        raw = str(reply.body[0]) if reply.body else "{}"
        return json.loads(raw)

    async def _mutter_monitor_workarea(
        self, details: dict[str, Any]
    ) -> Geometry | None:
        """Query `org.gnome.Mutter.DisplayConfig.GetCurrentState` for the window's monitor workarea."""
        try:
            bus = await self._ensure_connected()
            reply = await asyncio.wait_for(
                bus.call(
                    Message(
                        destination=_MUTTER_DISPLAY_DEST,
                        path=_MUTTER_DISPLAY_PATH,
                        interface=_MUTTER_DISPLAY_IFACE,
                        member="GetCurrentState",
                    )
                ),
                timeout=self._timeout_s,
            )
        except Exception as exc:  # noqa: BLE001
            log.debug("Mutter.DisplayConfig.GetCurrentState failed: %r", exc)
            return None
        if (
            reply.message_type == MessageType.ERROR
            or not reply.body
            or len(reply.body) < 3
        ):
            return None
        areas = _parse_mutter_logical_workareas(reply.body[1], reply.body[2])
        if not areas:
            return None

        if all(k in details for k in ("x", "y", "width", "height")):
            cx = int(details["x"]) + max(0, int(details["width"])) // 2
            cy = int(details["y"]) + max(0, int(details["height"])) // 2
            for geom, is_primary in areas:
                top_y = geom.y - (_GNOME_TOP_BAR_PX if is_primary else 0)
                full_h = geom.height + (_GNOME_TOP_BAR_PX if is_primary else 0)
                if geom.x <= cx < geom.x + geom.width and top_y <= cy < top_y + full_h:
                    return geom

        for geom, is_primary in areas:
            if is_primary:
                return geom
        return areas[0][0]

    async def _resolve_tile_area(self, wid: int, details: dict[str, Any]) -> Geometry:
        """Resolve monitor workarea `Geometry` for `wid` without any hardcoded screen size."""
        area_raw = details.get("area") or details.get("workarea")
        if isinstance(area_raw, dict):
            w = int(area_raw.get("width", 0))
            h = int(area_raw.get("height", 0))
            if w > 0 and h > 0:
                return Geometry(
                    x=int(area_raw.get("x", 0)),
                    y=int(area_raw.get("y", 0)),
                    width=w,
                    height=h,
                )

        body = f"""
        let target = null;
        for (let actor of global.get_window_actors()) {{
            let w = actor.get_meta_window();
            if (w && w.get_id() === {wid}) {{ target = w; break; }}
        }}
        if (!target) return JSON.stringify({{ok: false, error: "NOT_FOUND"}});
        let area = target.get_work_area_current_monitor();
        return JSON.stringify({{
            ok: true,
            x: Math.round(area.x),
            y: Math.round(area.y),
            width: Math.round(area.width),
            height: Math.round(area.height),
        }});
        """
        with contextlib.suppress(RuntimeError, TimeoutError):
            data = await self._eval_js(body)
            return Geometry(
                x=int(data["x"]),
                y=int(data["y"]),
                width=int(data["width"]),
                height=int(data["height"]),
            )

        mutter_area = await self._mutter_monitor_workarea(details)
        if mutter_area is not None:
            return mutter_area

        raise RuntimeError(
            "Could not determine monitor workarea for tiling on GNOME Shell."
        )

    async def _wc_workspace_count(
        self, items: list[dict[str, Any]], details: dict[str, Any]
    ) -> int:
        """Determine total available GNOME workspace count when using Window Calls."""
        raw_n = details.get("n_workspaces")
        if raw_n is not None and int(raw_n) >= 1:
            return int(raw_n)

        with contextlib.suppress(Exception):
            data = await self._eval_js(
                "return JSON.stringify({ok: true, count: global.workspace_manager.get_n_workspaces()});"
            )
            if int(data.get("count", 0)) >= 1:
                return int(data["count"])

        max_used_idx = max(
            (
                int(w.get("workspace", 0))
                for w in items
                if int(w.get("workspace", 0)) >= 0
            ),
            default=0,
        )
        # Dynamic workspaces always maintain 1 trailing empty workspace beyond max_used_idx.
        dynamic_count = max(2, max_used_idx + 2)

        if self._owns_bus and shutil.which("gsettings"):
            with contextlib.suppress(Exception):
                rc_dyn, out_dyn, _ = await run_cmd(
                    "gsettings",
                    "get",
                    "org.gnome.mutter",
                    "dynamic-workspaces",
                    timeout=1.0,
                )
                if rc_dyn == 0 and out_dyn.strip().lower() == "false":
                    rc_num, out_num, _ = await run_cmd(
                        "gsettings",
                        "get",
                        "org.gnome.desktop.wm.preferences",
                        "num-workspaces",
                        timeout=1.0,
                    )
                    if rc_num == 0:
                        tok = out_num.strip().split()[-1]
                        if tok.isdigit() and int(tok) >= 1:
                            return max(int(tok), max_used_idx + 1)
        return dynamic_count

    async def list(self) -> list[Win]:
        """List all normal open Mutter windows (excluding panels, desktop, and `skip_taskbar` actors)."""
        reply = await self._call_wc("List")
        if reply is not None:
            raw = str(reply.body[0]) if reply.body else "[]"
            items: list[dict[str, Any]] = json.loads(raw)
            out: list[Win] = []
            for item in items:
                # Filter to normal windows when window_type is present (Meta.WindowType.NORMAL == 0).
                if "window_type" in item and int(item["window_type"]) != 0:
                    continue
                out.append(_win_from_gnome_dict(item))
            return out

        body = """
        let out = [];
        for (let actor of global.get_window_actors()) {
            let w = actor.get_meta_window();
            if (!w || w.is_skip_taskbar() || w.get_window_type() !== 0) continue;
            let ws = w.get_workspace();
            out.push({
                id: w.get_id(),
                title: String(w.get_title() || ""),
                wm_class: String(w.get_wm_class() || ""),
                focus: Boolean(w.has_focus()),
                minimized: Boolean(w.minimized),
                maximized: Number(w.get_maximized ? w.get_maximized() : 0),
                fullscreen: Boolean(w.is_fullscreen()),
                workspace: ws ? ws.index() : 0,
            });
        }
        return JSON.stringify({ok: true, windows: out});
        """
        data = await self._eval_js(body)
        return [_win_from_gnome_dict(item) for item in data.get("windows", [])]

    async def active(self) -> Win | None:
        """Return the currently focused normal GNOME window, or `None`."""
        reply = await self._call_wc("List")
        if reply is not None:
            raw = str(reply.body[0]) if reply.body else "[]"
            items: list[dict[str, Any]] = json.loads(raw)
            for item in items:
                if "window_type" in item and int(item["window_type"]) != 0:
                    continue
                if bool(item.get("focus", False)):
                    return _win_from_gnome_dict(item)
            return None

        body = """
        let w = global.display.get_focus_window();
        if (!w || w.is_skip_taskbar() || w.get_window_type() !== 0) {
            return JSON.stringify({ok: true, window: null});
        }
        let ws = w.get_workspace();
        return JSON.stringify({
            ok: true,
            window: {
                id: w.get_id(),
                title: String(w.get_title() || ""),
                wm_class: String(w.get_wm_class() || ""),
                focus: true,
                minimized: Boolean(w.minimized),
                maximized: Number(w.get_maximized ? w.get_maximized() : 0),
                fullscreen: Boolean(w.is_fullscreen()),
                workspace: ws ? ws.index() : 0,
            }
        });
        """
        data = await self._eval_js(body)
        raw_win = data.get("window")
        return _win_from_gnome_dict(raw_win) if raw_win else None

    async def focus(self, win_id: str) -> None:
        """Unminimise (if needed) and activate `win_id` in GNOME Shell.

        Raises:
            WindowNotFoundError: If `win_id` no longer exists.
        """
        wid = _parse_win_id(win_id)
        reply = await self._call_wc("Activate", "u", [wid])
        if reply is not None:
            return

        body = f"""
        let target = null;
        for (let actor of global.get_window_actors()) {{
            let w = actor.get_meta_window();
            if (w && w.get_id() === {wid}) {{ target = w; break; }}
        }}
        if (!target) return JSON.stringify({{ok: false, error: "NOT_FOUND"}});
        if (target.minimized) target.unminimize();
        target.activate(global.get_current_time());
        return JSON.stringify({{ok: true}});
        """
        await self._eval_js(body)

    async def close(self, win_id: str) -> None:
        """Request GNOME Shell to close `win_id`.

        Raises:
            WindowNotFoundError: If `win_id` no longer exists.
        """
        wid = _parse_win_id(win_id)
        reply = await self._call_wc("Close", "u", [wid])
        if reply is not None:
            return

        body = f"""
        let target = null;
        for (let actor of global.get_window_actors()) {{
            let w = actor.get_meta_window();
            if (w && w.get_id() === {wid}) {{ target = w; break; }}
        }}
        if (!target) return JSON.stringify({{ok: false, error: "NOT_FOUND"}});
        target.delete(global.get_current_time());
        return JSON.stringify({{ok: true}});
        """
        await self._eval_js(body)

    async def set_state(
        self,
        win_id: str,
        *,
        minimized: bool | None = None,
        maximized: bool | None = None,
        fullscreen: bool | None = None,
    ) -> None:
        """Apply any non-`None` state flags (`fullscreen`, `maximized`, `minimized`) to `win_id`.

        Raises:
            WindowNotFoundError: If `win_id` no longer exists.
        """
        wid = _parse_win_id(win_id)

        rem_min = minimized
        rem_max = maximized
        rem_fs = fullscreen

        # Window Calls exposes Maximize/Unmaximize and Minimize/Unminimize, but not Fullscreen.
        # Clear each flag individually only when its Window Calls D-Bus method succeeds, so any
        # unhandled flag still falls through to `_eval_js`.
        if rem_max is not None:
            res = await self._call_wc(
                "Maximize" if rem_max else "Unmaximize", "u", [wid]
            )
            if res is not None:
                rem_max = None
        if rem_min is not None:
            res = await self._call_wc(
                "Minimize" if rem_min else "Unminimize", "u", [wid]
            )
            if res is not None:
                if not rem_min:
                    await self._call_wc("Activate", "u", [wid])
                rem_min = None

        if rem_min is None and rem_max is None and rem_fs is None:
            return

        min_lit = "null" if rem_min is None else ("true" if rem_min else "false")
        max_lit = "null" if rem_max is None else ("true" if rem_max else "false")
        fs_lit = "null" if rem_fs is None else ("true" if rem_fs else "false")
        body = f"""
        let target = null;
        for (let actor of global.get_window_actors()) {{
            let w = actor.get_meta_window();
            if (w && w.get_id() === {wid}) {{ target = w; break; }}
        }}
        if (!target) return JSON.stringify({{ok: false, error: "NOT_FOUND"}});
        let minVal = {min_lit};
        let maxVal = {max_lit};
        let fsVal = {fs_lit};
        if (fsVal !== null) {{
            if (fsVal) target.make_fullscreen();
            else target.unmake_fullscreen();
        }}
        if (maxVal !== null) {{
            if (maxVal) target.maximize(3);
            else target.unmaximize(3);
        }}
        if (minVal !== null) {{
            if (minVal) target.minimize();
            else {{
                target.unminimize();
                target.activate(global.get_current_time());
            }}
        }}
        return JSON.stringify({{ok: true}});
        """
        await self._eval_js(body)

    async def tile(self, win_id: str, side: str) -> None:
        """Unmaximise, focus, and snap `win_id` to `side` of its monitor work area.

        Raises:
            ValueError: If `side` is not a supported tile side.
            WindowNotFoundError: If `win_id` no longer exists.
            RuntimeError: If the monitor work area cannot be determined.
        """
        norm_side = normalize_tile_side(side)
        wid = _parse_win_id(win_id)

        details = await self._wc_details(wid)
        if details is not None:
            area = await self._resolve_tile_area(wid, details)
            target = _tile_geometry_for_area(area, norm_side)
            await self._call_wc("Unmaximize", "u", [wid])
            await self._call_wc("Activate", "u", [wid])
            await self._call_wc(
                "MoveResize",
                "uiiii",
                [wid, target.x, target.y, target.width, target.height],
            )
            return

        body = f"""
        let target = null;
        for (let actor of global.get_window_actors()) {{
            let w = actor.get_meta_window();
            if (w && w.get_id() === {wid}) {{ target = w; break; }}
        }}
        if (!target) return JSON.stringify({{ok: false, error: "NOT_FOUND"}});
        let area = target.get_work_area_current_monitor();
        return JSON.stringify({{
            ok: true,
            x: Math.round(area.x),
            y: Math.round(area.y),
            width: Math.round(area.width),
            height: Math.round(area.height),
        }});
        """
        data = await self._eval_js(body)
        area = Geometry(
            x=int(data["x"]),
            y=int(data["y"]),
            width=int(data["width"]),
            height=int(data["height"]),
        )
        target_geom = _tile_geometry_for_area(area, norm_side)
        await self.set_state(win_id, maximized=False, fullscreen=False)
        await self.focus(win_id)
        await self.set_geometry(win_id, target_geom)

    async def geometry(self, win_id: str) -> Geometry:
        """Read frame `Geometry` for `win_id` in compositor pixels.

        Raises:
            WindowNotFoundError: If `win_id` no longer exists.
        """
        wid = _parse_win_id(win_id)
        details = await self._wc_details(wid)
        if details is not None:
            return Geometry(
                x=int(details["x"]),
                y=int(details["y"]),
                width=int(details["width"]),
                height=int(details["height"]),
            )

        body = f"""
        let target = null;
        for (let actor of global.get_window_actors()) {{
            let w = actor.get_meta_window();
            if (w && w.get_id() === {wid}) {{ target = w; break; }}
        }}
        if (!target) return JSON.stringify({{ok: false, error: "NOT_FOUND"}});
        let fg = target.get_frame_rect();
        return JSON.stringify({{
            ok: true,
            x: Math.round(fg.x),
            y: Math.round(fg.y),
            width: Math.round(fg.width),
            height: Math.round(fg.height),
        }});
        """
        data = await self._eval_js(body)
        return Geometry(
            x=int(data["x"]),
            y=int(data["y"]),
            width=int(data["width"]),
            height=int(data["height"]),
        )

    async def set_geometry(self, win_id: str, g: Geometry) -> None:
        """Move and resize `win_id` to `g` in compositor pixels.

        Raises:
            WindowNotFoundError: If `win_id` no longer exists.
        """
        wid = _parse_win_id(win_id)
        reply = await self._call_wc(
            "MoveResize",
            "uiiii",
            [wid, int(g.x), int(g.y), int(g.width), int(g.height)],
        )
        if reply is not None:
            return

        body = f"""
        let target = null;
        for (let actor of global.get_window_actors()) {{
            let w = actor.get_meta_window();
            if (w && w.get_id() === {wid}) {{ target = w; break; }}
        }}
        if (!target) return JSON.stringify({{ok: false, error: "NOT_FOUND"}});
        target.move_resize_frame(true, {int(g.x)}, {int(g.y)}, {int(g.width)}, {int(g.height)});
        return JSON.stringify({{ok: true}});
        """
        await self._eval_js(body)

    async def move_to_desktop(self, win_id: str, desktop: int) -> None:
        """Move `win_id` to 1-based virtual `desktop`, raising `ValueError` if out of range.

        Raises:
            ValueError: If `desktop < 1` or exceeds the available workspace count.
            WindowNotFoundError: If `win_id` no longer exists.
        """
        if desktop < 1:
            raise ValueError("Desktop number must be at least 1")
        wid = _parse_win_id(win_id)
        idx = int(desktop) - 1

        list_reply = await self._call_wc("List")
        if list_reply is not None:
            details = await self._wc_details(wid)
            assert details is not None
            items: list[dict[str, Any]] = json.loads(
                str(list_reply.body[0]) if list_reply.body else "[]"
            )
            ws_count = await self._wc_workspace_count(items, details)
            if idx >= ws_count:
                raise ValueError(
                    f"Desktop {desktop} does not exist (only {ws_count} available)"
                )
            try:
                reply = await self._call_wc("MoveToWorkspace", "uu", [wid, idx])
            except RuntimeError as exc:
                low = str(exc).lower()
                if "workspace" in low or "null" in low or "range" in low:
                    raise ValueError(
                        f"Desktop {desktop} does not exist (only {ws_count} available)"
                    ) from exc
                raise
            if reply is not None:
                return

        body = f"""
        let target = null;
        for (let actor of global.get_window_actors()) {{
            let w = actor.get_meta_window();
            if (w && w.get_id() === {wid}) {{ target = w; break; }}
        }}
        if (!target) return JSON.stringify({{ok: false, error: "NOT_FOUND"}});
        let mgr = global.workspace_manager;
        let count = mgr.get_n_workspaces();
        let idx = {idx};
        if (idx < 0 || idx >= count) {{
            return JSON.stringify({{ok: false, error: "DESKTOP_OUT_OF_RANGE:" + count}});
        }}
        target.change_workspace_by_index(idx, false);
        return JSON.stringify({{ok: true}});
        """
        try:
            await self._eval_js(body)
        except RuntimeError as exc:
            msg = str(exc)
            if msg.startswith("DESKTOP_OUT_OF_RANGE:"):
                count = msg.split(":", 1)[1]
                raise ValueError(
                    f"Desktop {desktop} does not exist (only {count} available)"
                ) from exc
            raise
