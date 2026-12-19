"""GNOME Shell Wayland/X11 WindowManager via Window Calls D-Bus extension + Shell Eval fallback."""

import asyncio
import contextlib
import json
import logging
from typing import Any

from dbus_fast import Message, MessageType
from dbus_fast.aio import MessageBus

from ..base import Geometry, Win, WindowNotFoundError
from ..kde.windows import normalize_tile_side

log = logging.getLogger(__name__)

_SHELL_DEST = "org.gnome.Shell"
_SHELL_PATH = "/org/gnome/Shell"
_SHELL_IFACE = "org.gnome.Shell"

_WC_PATH = "/org/gnome/Shell/Extensions/Windows"
_WC_IFACE = "org.gnome.Shell.Extensions.Windows"

_DEFAULT_WORKAREA = Geometry(0, 0, 1920, 1080)


def _tile_geometry_for_area(area: Geometry, side: str) -> Geometry:
    """Compute half/quarter tile geometry inside `area` for a normalized tile side."""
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


def _win_from_gnome_dict(d: dict[str, Any]) -> Win:
    """Convert a Window Calls or GNOME Shell Eval window dict into a `Win`."""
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
        # Meta.MaximizeFlags: HORIZONTAL=1, VERTICAL=2, BOTH=3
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
    try:
        return int(win_id)
    except (TypeError, ValueError) as exc:
        raise WindowNotFoundError("That window is gone") from exc


class GnomeWindowManager:
    """GNOME Shell window manager backed by Window Calls D-Bus extension with Shell Eval fallback."""

    def __init__(
        self,
        *,
        timeout_s: float = 3.0,
        bus: MessageBus | None = None,
    ) -> None:
        self._timeout_s = timeout_s
        self._bus: MessageBus | None = bus
        self._owns_bus = bus is None
        self._lock = asyncio.Lock()

    async def _ensure_connected(self) -> MessageBus:
        if self._bus is not None and getattr(self._bus, "connected", True):
            return self._bus
        async with self._lock:
            if self._bus is not None and getattr(self._bus, "connected", True):
                return self._bus
            self._bus = await MessageBus().connect()
            self._owns_bus = True
            return self._bus

    async def aclose(self) -> None:
        """Disconnect the session D-Bus connection cleanly."""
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
        """Call a method on `org.gnome.Shell.Extensions.Windows`; return None if extension absent."""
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
        """Run a short GNOME Shell JS snippet via `org.gnome.Shell.Eval` and parse JSON reply."""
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
        reply = await self._call_wc("Details", "u", [wid])
        if reply is None:
            return None
        raw = str(reply.body[0]) if reply.body else "{}"
        return json.loads(raw)

    async def list(self) -> list[Win]:
        reply = await self._call_wc("List")
        if reply is not None:
            raw = str(reply.body[0]) if reply.body else "[]"
            items: list[dict[str, Any]] = json.loads(raw)
            out: list[Win] = []
            for item in items:
                # Filter to normal windows when window_type is present (Meta.WindowType.NORMAL == 0)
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
        reply = await self._call_wc("List")
        if reply is not None:
            raw = str(reply.body[0]) if reply.body else "[]"
            items: list[dict[str, Any]] = json.loads(raw)
            for item in items:
                if bool(item.get("focus", False)):
                    return _win_from_gnome_dict(item)
            return None

        body = """
        let w = global.display.get_focus_window();
        if (!w) return JSON.stringify({ok: true, window: null});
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
        wid = _parse_win_id(win_id)

        # Try Window Calls extension when fullscreen is not requested (Window Calls lacks Fullscreen).
        if fullscreen is None:
            handled = False
            if maximized is not None:
                res = await self._call_wc(
                    "Maximize" if maximized else "Unmaximize", "u", [wid]
                )
                if res is not None:
                    handled = True
            if minimized is not None:
                res = await self._call_wc(
                    "Minimize" if minimized else "Unminimize", "u", [wid]
                )
                if res is not None:
                    handled = True
                    if not minimized:
                        await self._call_wc("Activate", "u", [wid])
            if handled or (maximized is None and minimized is None):
                return

        min_lit = "null" if minimized is None else ("true" if minimized else "false")
        max_lit = "null" if maximized is None else ("true" if maximized else "false")
        fs_lit = "null" if fullscreen is None else ("true" if fullscreen else "false")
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
        norm_side = normalize_tile_side(side)
        wid = _parse_win_id(win_id)

        details = await self._wc_details(wid)
        if details is not None:
            area_raw = details.get("area") or details.get("workarea")
            if isinstance(area_raw, dict):
                area = Geometry(
                    x=int(area_raw.get("x", 0)),
                    y=int(area_raw.get("y", 0)),
                    width=int(area_raw.get("width", _DEFAULT_WORKAREA.width)),
                    height=int(area_raw.get("height", _DEFAULT_WORKAREA.height)),
                )
            else:
                area = _DEFAULT_WORKAREA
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
        if desktop < 1:
            raise ValueError("Desktop number must be at least 1")
        wid = _parse_win_id(win_id)
        idx = int(desktop) - 1

        reply = await self._call_wc("MoveToWorkspace", "uu", [wid, idx])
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
