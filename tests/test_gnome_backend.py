"""Unit tests for the GNOME desktop backend adapters and selection."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import aiosqlite
import pytest
from dbus_fast import MessageType
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from vesper.agent.adapters import tools_for_profile
from vesper.agent.langchain_backend import LangChainBackend
from vesper.backends.base import Geometry, WindowNotFoundError
from vesper.backends.gnome import (
    GnomeBrightness,
    GnomeClipboard,
    GnomePower,
    GnomeScreenshot,
    GnomeWindowManager,
    build_gnome_backends,
)
from vesper.backends.gnome.windows import _tile_geometry_for_area, _win_from_gnome_dict
from vesper.backends.select import select_backend
from vesper.bus import EventBus
from vesper.config import Config
from vesper.db import Db
from vesper.eval.scripted import ScriptedModel
from vesper.handlers.audit import AuditLog
from vesper.handlers.dispatcher import Dispatcher
from vesper.handlers.registry import Registry
from vesper.handlers.system import register_system_handlers
from vesper.handlers.undo import UndoLog
from vesper.handlers.windows import display_app_name, register_window_handlers
from vesper.index.apps import AppIndex
from vesper.index.bookmarks import BookmarkIndex
from vesper.index.files import FileIndex
from vesper.index.music import MusicIndex
from vesper.index.recents import RecentIndex
from vesper.index.store import EntityStore
from vesper.prompts import Prompts
from vesper.protocol import EventType
from vesper.state import StateMachine


@dataclass
class _FakeReply:
    message_type: MessageType = MessageType.METHOD_RETURN
    body: list[Any] | None = None
    error_name: str = ""

    def __post_init__(self) -> None:
        if self.body is None:
            self.body = []


class _FakeDbus:
    """Minimal async D-Bus stub recording calls and dispatching to a handler."""

    def __init__(self, handler) -> None:
        self._handler = handler
        self.connected = True
        self.calls: list[tuple[str, str, str, list[Any]]] = []

    async def call(self, msg) -> _FakeReply:
        self.calls.append((msg.path, msg.interface, msg.member, list(msg.body or [])))
        return self._handler(msg)

    def disconnect(self) -> None:
        self.connected = False


def test_select_backend_gnome_populates_all_adapters():
    desk, backends = select_backend(env_desktop="ubuntu:GNOME", has_backlight=True)
    assert desk == "gnome"
    assert backends.desktop == "gnome"
    for name in (
        "apps",
        "audio",
        "media",
        "brightness",
        "network",
        "screenshot",
        "clipboard",
        "power",
        "windows",
    ):
        assert backends.has(name), f"Expected GNOME backend to provide {name}"
    assert isinstance(backends.brightness, GnomeBrightness)
    assert isinstance(backends.clipboard, GnomeClipboard)
    assert isinstance(backends.power, GnomePower)
    assert isinstance(backends.screenshot, GnomeScreenshot)
    assert isinstance(backends.windows, GnomeWindowManager)

    # Without backlight hardware, brightness is None
    _, no_bl = select_backend(override="gnome", has_backlight=False)
    assert not no_bl.has("brightness")


def test_gnome_friendly_app_names():
    assert display_app_name("org.gnome.Terminal") == "Terminal"
    assert display_app_name("org.gnome.Nautilus") == "Files"
    assert display_app_name("org.gnome.Console") == "Console"
    assert display_app_name("org.gnome.TextEditor") == "Text Editor"


async def test_gnome_cli_adapters_with_fake_runner(tmp_path: Path):
    calls: list[tuple[list[str], bytes | None]] = []

    async def fake_runner(
        *argv: str, timeout: float = 5.0, stdin: bytes | None = None
    ) -> tuple[int, str, str]:
        calls.append((list(argv), stdin))
        if argv[:2] == ("wpctl", "get-volume"):
            return 0, "Volume: 0.50\n", ""
        if argv[:2] == ("brightnessctl", "-m"):
            return 0, "intel_backlight,backlight,120,60%,200\n", ""
        if argv[:2] == ("wl-paste", "--no-newline"):
            return 0, "hello from gnome", ""
        if argv[:2] == ("nmcli", "radio"):
            return 0, "enabled\n", ""
        if argv[:2] == ("bluetoothctl", "show"):
            return 0, "Controller AA:BB\n\tPowered: yes\n", ""
        if argv[:2] == ("playerctl", "metadata"):
            return 0, "Playing\tMiles Davis\tSo What\n", ""
        if argv[:1] == ("gnome-screenshot",):
            out = Path(argv[argv.index("-f") + 1])
            out.write_bytes(b"PNG")
            return 0, "", ""
        return 0, "", ""

    b = build_gnome_backends(runner=fake_runner, has_backlight=True)
    assert b.audio is not None
    assert await b.audio.get_volume() == (50, False)
    await b.audio.set_volume(75)
    assert ["wpctl", "set-volume", "-l", "1.0", "@DEFAULT_AUDIO_SINK@", "75%"] in [
        c[0] for c in calls
    ]

    assert b.brightness is not None
    assert await b.brightness.get_brightness() == 60
    await b.brightness.set_brightness(80)
    await b.brightness.adjust_brightness(-10)
    assert ["brightnessctl", "set", "80%"] in [c[0] for c in calls]
    assert ["brightnessctl", "set", "50%"] in [c[0] for c in calls]

    assert b.clipboard is not None
    assert await b.clipboard.read() == "hello from gnome"
    await b.clipboard.copy_text("copied")
    assert (["wl-copy"], b"copied") in calls

    assert b.screenshot is not None
    shot_active = await b.screenshot.take("active", tmp_path / "shots" / "a.png")
    shot_full = await b.screenshot.take("full", tmp_path / "shots" / "f.png")
    assert shot_active.exists() and shot_full.exists()
    assert ["gnome-screenshot", "-w", "-f", str(shot_active)] in [c[0] for c in calls]
    assert ["gnome-screenshot", "-f", str(shot_full)] in [c[0] for c in calls]

    assert b.power is not None
    await b.power.lock_screen()
    assert ["loginctl", "lock-session"] in [c[0] for c in calls]

    assert b.network is not None
    assert await b.network.get_wifi() is True
    assert await b.network.get_bluetooth() is True

    assert b.media is not None
    assert await b.media.pause() == "player"
    assert ["playerctl", "pause"] in [c[0] for c in calls]
    assert await b.media.now_playing() == {
        "title": "So What",
        "artist": "Miles Davis",
        "status": "Playing",
        "player": "player",
    }

    assert b.apps is not None
    await b.apps.launch_desktop("/usr/share/applications/org.gnome.Nautilus.desktop")
    assert any("gio" in c[0] for c in calls)


async def test_write_selection_daemon_does_not_hang_on_forking_child(tmp_path: Path):
    """Verify `_write_selection_daemon` returns promptly when a child forks like `wl-copy`."""
    import os
    import signal
    import sys

    from vesper.backends.gnome.clip import _write_daemon_stdin

    out_file = tmp_path / "copied.txt"
    pid_file = tmp_path / "daemon.pid"
    script = (
        "import os, sys, time\n"
        "data = sys.stdin.buffer.read()\n"
        f"open({str(out_file)!r}, 'wb').write(data)\n"
        "pid = os.fork()\n"
        "if pid == 0:\n"
        "    time.sleep(10)\n"
        "    os._exit(0)\n"
        f"open({str(pid_file)!r}, 'w').write(str(pid))\n"
    )
    rc = await _write_daemon_stdin(
        sys.executable, "-c", script, data=b"wayland-clip", timeout=1.0
    )
    try:
        assert rc == 0
        assert out_file.read_bytes() == b"wayland-clip"
    finally:
        if pid_file.exists():
            child_pid = int(pid_file.read_text(encoding="utf-8").strip())
            try:
                os.kill(child_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def test_tile_geometry_and_win_dict_parsing():
    area = Geometry(0, 32, 1920, 1048)
    assert _tile_geometry_for_area(area, "left") == Geometry(0, 32, 960, 1048)
    assert _tile_geometry_for_area(area, "right") == Geometry(960, 32, 960, 1048)
    assert _tile_geometry_for_area(area, "top left") == Geometry(0, 32, 960, 524)
    assert _tile_geometry_for_area(area, "bottom-right") == Geometry(960, 556, 960, 524)
    with pytest.raises(ValueError):
        _tile_geometry_for_area(area, "diagonal")

    w = _win_from_gnome_dict(
        {
            "id": 42,
            "title": "Home — Files",
            "wm_class": "org.gnome.Nautilus",
            "focus": True,
            "minimized": False,
            "maximized": 3,
            "fullscreen": False,
            "workspace": 1,
        }
    )
    assert w.id == "42"
    assert w.app == "org.gnome.Nautilus"
    assert w.active is True
    assert w.maximized is True
    assert w.desktop == 2


async def test_gnome_window_manager_window_calls_extension_path():
    windows_data = [
        {
            "id": 101,
            "title": "Docs - Firefox",
            "wm_class": "firefox",
            "focus": True,
            "minimized": False,
            "maximized": 0,
            "fullscreen": False,
            "workspace": 0,
            "window_type": 0,
            "x": 100,
            "y": 60,
            "width": 1000,
            "height": 700,
            "area": {"x": 0, "y": 32, "width": 1920, "height": 1048},
        },
        {
            "id": 202,
            "title": "Desktop",
            "wm_class": "gnome-shell",
            "focus": False,
            "workspace": 0,
            "window_type": 1,
        },
    ]

    def handler(msg) -> _FakeReply:
        if msg.member == "List":
            return _FakeReply(body=[json.dumps(windows_data)])
        if msg.member == "Details":
            wid = msg.body[0]
            for w in windows_data:
                if w["id"] == wid:
                    return _FakeReply(body=[json.dumps(w)])
            return _FakeReply(
                message_type=MessageType.ERROR,
                error_name="org.gnome.gjs.JSError.Error",
                body=["Window not found"],
            )
        if msg.member in (
            "Activate",
            "Close",
            "Minimize",
            "Unminimize",
            "Maximize",
            "Unmaximize",
            "MoveResize",
            "MoveToWorkspace",
        ):
            return _FakeReply(body=[])
        return _FakeReply(
            message_type=MessageType.ERROR,
            error_name="org.freedesktop.DBus.Error.UnknownMethod",
            body=["unknown"],
        )

    bus = _FakeDbus(handler)
    wm = GnomeWindowManager(bus=bus)  # type: ignore[arg-type]

    listed = await wm.list()
    assert len(listed) == 1
    assert (
        listed[0].id == "101" and listed[0].app == "firefox" and listed[0].desktop == 1
    )

    active = await wm.active()
    assert active is not None and active.id == "101"

    assert await wm.geometry("101") == Geometry(100, 60, 1000, 700)

    await wm.focus("101")
    await wm.set_state("101", maximized=True)
    await wm.set_state("101", minimized=False)
    await wm.tile("101", "right")
    await wm.set_geometry("101", Geometry(10, 20, 800, 600))
    await wm.move_to_desktop("101", 2)
    await wm.close("101")

    members = [c[2] for c in bus.calls]
    assert "Activate" in members
    assert "Maximize" in members
    assert "Unminimize" in members
    assert "MoveResize" in members
    assert "MoveToWorkspace" in members
    assert "Close" in members

    # Verify tile("101", "right") used workarea (0, 32, 1920, 1048)
    move_calls = [c[3] for c in bus.calls if c[2] == "MoveResize"]
    assert [101, 960, 32, 960, 1048] in move_calls
    # Verify move_to_desktop(2) converted 1-based -> 0-based workspace 1
    ws_calls = [c[3] for c in bus.calls if c[2] == "MoveToWorkspace"]
    assert ws_calls == [[101, 1]]

    with pytest.raises(WindowNotFoundError):
        await wm.geometry("999")
    with pytest.raises(WindowNotFoundError):
        await wm.focus("not-an-int")
    with pytest.raises(ValueError):
        await wm.move_to_desktop("101", 0)


async def test_gnome_window_manager_shell_eval_fallback():
    def handler(msg) -> _FakeReply:
        if msg.interface == "org.gnome.Shell.Extensions.Windows":
            return _FakeReply(
                message_type=MessageType.ERROR,
                error_name="org.freedesktop.DBus.Error.UnknownObject",
                body=["No such object path '/org/gnome/Shell/Extensions/Windows'"],
            )
        if msg.member == "Eval":
            script = msg.body[0]
            if "get_focus_window" in script:
                return _FakeReply(
                    body=[
                        True,
                        json.dumps(
                            {
                                "ok": True,
                                "window": {
                                    "id": 7,
                                    "title": "Terminal",
                                    "wm_class": "org.gnome.Terminal",
                                    "focus": True,
                                    "minimized": False,
                                    "maximized": 0,
                                    "fullscreen": False,
                                    "workspace": 0,
                                },
                            }
                        ),
                    ]
                )
            if "DESKTOP_OUT_OF_RANGE" in script:
                return _FakeReply(
                    body=[
                        True,
                        json.dumps({"ok": False, "error": "DESKTOP_OUT_OF_RANGE:2"}),
                    ]
                )
            if "get_id() === 999" in script:
                return _FakeReply(
                    body=[True, json.dumps({"ok": False, "error": "NOT_FOUND"})]
                )
            return _FakeReply(body=[True, json.dumps({"ok": True})])
        return _FakeReply(message_type=MessageType.ERROR, body=["unexpected"])

    bus = _FakeDbus(handler)
    wm = GnomeWindowManager(bus=bus)  # type: ignore[arg-type]

    active = await wm.active()
    assert (
        active is not None and active.id == "7" and active.app == "org.gnome.Terminal"
    )

    await wm.set_state("7", fullscreen=True)
    with pytest.raises(WindowNotFoundError):
        await wm.close("999")
    with pytest.raises(ValueError, match="only 2 available"):
        await wm.move_to_desktop("7", 5)


def test_sysfs_backlight_device_reader(tmp_path: Path, monkeypatch):
    from vesper.backends.gnome import brightness as br_mod

    bl = tmp_path / "backlight"
    dev = bl / "amdgpu_bl2"
    dev.mkdir(parents=True)
    (dev / "brightness").write_text("655\n", encoding="utf-8")
    (dev / "max_brightness").write_text("65535\n", encoding="utf-8")
    orig_path = br_mod.Path

    def _fake_path(p):
        if str(p) == "/sys/class/backlight":
            return bl
        return orig_path(p)

    monkeypatch.setattr(br_mod, "Path", _fake_path)
    assert br_mod._sysfs_backlight_device() == ("amdgpu_bl2", 655, 65535)


async def test_brightness_adjust_clamps_to_minimum_one_percent():
    """`adjust_brightness(-10)` from 5% clamps to 1% (never 0% blackout)."""
    calls: list[list[str]] = []
    current_pct = 5

    async def fake_runner(
        *argv: str, timeout: float = 5.0, stdin: bytes | None = None
    ) -> tuple[int, str, str]:
        calls.append(list(argv))
        if argv[:2] == ("brightnessctl", "-m"):
            return 0, f"amdgpu_bl2,backlight,13,{current_pct}%,255\n", ""
        return 0, "", ""

    br = GnomeBrightness(runner=fake_runner)
    await br.adjust_brightness(-10)
    assert ["brightnessctl", "set", "1%"] in calls
    assert ["brightnessctl", "set", "0%"] not in calls

    calls.clear()
    current_pct = 95
    await br.adjust_brightness(15)
    assert ["brightnessctl", "set", "100%"] in calls


async def test_brightness_dbus_and_sysfs_logind_fallbacks_when_dbus_raises(
    tmp_path: Path, monkeypatch
):
    """If session D-Bus raises `OSError`/`TimeoutError`, brightness falls back to sysfs + logind."""
    import dbus_fast.aio as dbus_aio
    from dbus_fast import BusType, Variant

    from vesper.backends.gnome import brightness as br_mod

    monkeypatch.setattr(br_mod.shutil, "which", lambda _name: None)

    bl = tmp_path / "backlight"
    dev = bl / "amdgpu_bl2"
    dev.mkdir(parents=True)
    (dev / "brightness").write_text("2500\n", encoding="utf-8")
    (dev / "max_brightness").write_text("10000\n", encoding="utf-8")
    orig_path = br_mod.Path
    monkeypatch.setattr(
        br_mod,
        "Path",
        lambda p: bl if str(p) == "/sys/class/backlight" else orig_path(p),
    )

    system_calls: list[tuple[str, list[Any]]] = []

    class _FakeMessageBus:
        def __init__(self, bus_type: BusType = BusType.SESSION, **_kw) -> None:
            self.bus_type = bus_type

        async def connect(self):
            if self.bus_type == BusType.SESSION:
                raise OSError("session D-Bus socket unavailable")
            return self

        async def call(self, msg):
            system_calls.append((msg.member, list(msg.body or [])))
            return _FakeReply(body=[])

        def disconnect(self) -> None:
            pass

    monkeypatch.setattr(dbus_aio, "MessageBus", _FakeMessageBus)

    br = GnomeBrightness()
    # Session D-Bus raised OSError -> falls through cleanly to sysfs (2500 / 10000 = 25%).
    assert await br.get_brightness() == 25
    # Session D-Bus raised OSError -> falls through cleanly to system-bus logind SetBrightness.
    await br.set_brightness(40)
    assert system_calls == [("SetBrightness", ["backlight", "amdgpu_bl2", 4000])]

    # Also verify GNOME Power session D-Bus path when session D-Bus succeeds (GNOME <= 48).
    session_calls: list[tuple[str, list[Any]]] = []

    class _SessionBusOk:
        def __init__(self, **_kw) -> None:
            pass

        async def connect(self):
            return self

        async def call(self, msg):
            session_calls.append((msg.member, list(msg.body or [])))
            if msg.member == "Get":
                return _FakeReply(body=[Variant("i", 68)])
            return _FakeReply(body=[])

        def disconnect(self) -> None:
            pass

    monkeypatch.setattr(dbus_aio, "MessageBus", _SessionBusOk)
    assert await br.get_brightness() == 68
    await br.set_brightness(55)
    assert any(m == "Set" for m, _ in session_calls)


def test_has_gsd_brightness_and_build_gnome_backends_missing_bins(monkeypatch):
    """`check_bins=True` disables missing CLI-only adapters and checks `has_gsd_brightness`."""
    import subprocess

    import vesper.backends.gnome as gnome_mod
    from vesper.backends.gnome import brightness as br_mod

    monkeypatch.setattr(br_mod.shutil, "which", lambda _n: "/usr/bin/busctl")
    monkeypatch.setattr(
        br_mod.subprocess,
        "run",
        lambda *_a, **_kw: subprocess.CompletedProcess(
            [], 0, stdout="i 75\n", stderr=""
        ),
    )
    assert br_mod.has_gsd_brightness() is True

    monkeypatch.setattr(
        br_mod.subprocess,
        "run",
        lambda *_a, **_kw: subprocess.CompletedProcess(
            [], 0, stdout="i -1\n", stderr=""
        ),
    )
    assert br_mod.has_gsd_brightness() is False

    # Missing all CLI binaries with check_bins=True and no backlight
    monkeypatch.setattr(gnome_mod.shutil, "which", lambda _n: None)
    monkeypatch.setattr(gnome_mod, "has_system_backlight", lambda: False)
    monkeypatch.setattr(gnome_mod, "has_gsd_brightness", lambda: False)

    b = gnome_mod.build_gnome_backends(check_bins=True)
    assert b.audio is None
    assert b.network is None
    assert b.clipboard is None
    assert b.brightness is None
    # D-Bus-capable adapters remain populated
    assert b.media is not None
    assert b.screenshot is not None
    assert b.power is not None
    assert b.windows is not None


async def test_power_dbus_lock_fallback_and_error_handling(monkeypatch):
    """`GnomePower` falls back to `org.gnome.ScreenSaver.Lock` and wraps D-Bus errors cleanly."""
    import dbus_fast.aio as dbus_aio

    from vesper.backends.gnome import power as pwr_mod

    async def failing_loginctl(*_argv: str, **_kw) -> tuple[int, str, str]:
        return 1, "", "Failed to lock session"

    # Use run_cmd sentinel via monkeypatch so live D-Bus fallback path executes
    monkeypatch.setattr(pwr_mod, "run_cmd", failing_loginctl)

    locked = []

    class _LockBusOk:
        async def connect(self):
            return self

        async def call(self, msg):
            locked.append(msg.member)
            return _FakeReply(body=[])

        def disconnect(self) -> None:
            pass

    monkeypatch.setattr(dbus_aio, "MessageBus", _LockBusOk)
    pwr = GnomePower(runner=failing_loginctl)
    await pwr.lock_screen()
    assert locked == ["Lock"]

    class _LockBusBoom:
        async def connect(self):
            raise TimeoutError("D-Bus connect timed out")

    monkeypatch.setattr(dbus_aio, "MessageBus", _LockBusBoom)
    with pytest.raises(RuntimeError, match="Failed to lock session"):
        await pwr.lock_screen()


async def test_screenshot_shell_dbus_and_xdg_portal_fallbacks(
    tmp_path: Path, monkeypatch
):
    """`GnomeScreenshot` falls back from `Shell.Screenshot` (`AccessDenied`) to XDG Portal."""
    import asyncio as _asyncio

    import dbus_fast.aio as dbus_aio
    from dbus_fast import Message, Variant

    from vesper.backends.gnome import shot as shot_mod

    monkeypatch.setattr(shot_mod.shutil, "which", lambda _n: None)

    portal_src = tmp_path / "portal_tmp.png"
    portal_src.write_bytes(b"PORTAL_PNG_BYTES")

    class _PortalFallbackBus:
        def __init__(self) -> None:
            self.unique_name = ":1.42"
            self._handlers = []

        async def connect(self):
            return self

        def add_message_handler(self, fn) -> None:
            self._handlers.append(fn)

        async def call(self, msg):
            if msg.interface == "org.gnome.Shell.Screenshot":
                return _FakeReply(
                    message_type=MessageType.ERROR,
                    error_name="org.freedesktop.DBus.Error.AccessDenied",
                    body=["Screenshot is not allowed"],
                )
            if msg.member == "AddMatch":
                return _FakeReply(body=[])
            if msg.interface == "org.freedesktop.portal.Screenshot":
                opts = msg.body[1]
                tok = opts["handle_token"].value
                req_path = f"/org/freedesktop/portal/desktop/request/1_42/{tok}"
                sig = Message(
                    path=req_path,
                    interface="org.freedesktop.portal.Request",
                    member="Response",
                    signature="ua{sv}",
                    body=[0, {"uri": Variant("s", portal_src.as_uri())}],
                    serial=1,
                )
                sig.message_type = MessageType.SIGNAL
                _asyncio.get_running_loop().call_soon(
                    lambda: [h(sig) for h in self._handlers]
                )
                return _FakeReply(body=[req_path])
            return _FakeReply(body=[])

        def disconnect(self) -> None:
            pass

    monkeypatch.setattr(dbus_aio, "MessageBus", _PortalFallbackBus)
    dest = tmp_path / "shots" / "captured.png"
    shot = GnomeScreenshot()
    out = await shot.take("full", dest)
    assert out == dest
    assert dest.read_bytes() == b"PORTAL_PNG_BYTES"
    assert not portal_src.exists()


async def test_clipboard_empty_wayland_xclip_fallback_and_wl_copy_error_surfacing(
    monkeypatch,
):
    """Empty Wayland clipboard returns `""`; `wl-copy` failure surfaces when X11 tools absent."""
    from vesper.backends.gnome import clip as clip_mod

    # 1. Fake runner: wl-paste rc=1 "Nothing is copied" -> ""
    async def empty_wl_runner(*argv: str, **_kw) -> tuple[int, str, str]:
        if argv[0] == "wl-paste":
            return 1, "", "Nothing is copied\n"
        return 0, "", ""

    c_empty = GnomeClipboard(runner=empty_wl_runner)
    assert await c_empty.read() == ""

    # 2. Live runner path with only wl-paste/wl-copy installed: empty -> "", wl-copy rc=2 -> error
    monkeypatch.setattr(clip_mod, "run_cmd", empty_wl_runner)
    monkeypatch.setattr(
        clip_mod.shutil,
        "which",
        lambda name: f"/usr/bin/{name}" if name in ("wl-paste", "wl-copy") else None,
    )
    c_live_wl = GnomeClipboard(runner=empty_wl_runner)
    assert await c_live_wl.read() == ""

    async def failing_daemon(*_argv: str, **_kw) -> int:
        return 2

    monkeypatch.setattr(clip_mod, "_write_daemon_stdin", failing_daemon)
    with pytest.raises(RuntimeError, match=r"wl-copy failed \(rc=2\)"):
        await c_live_wl.copy_text("boom")

    # 3. X11 xclip fallback when wl-clipboard is not installed
    xclip_calls: list[list[str]] = []

    async def xclip_runner(*argv: str, **_kw) -> tuple[int, str, str]:
        xclip_calls.append(list(argv))
        return 0, "from-x11-clip", ""

    monkeypatch.setattr(clip_mod, "run_cmd", xclip_runner)
    monkeypatch.setattr(
        clip_mod.shutil,
        "which",
        lambda name: "/usr/bin/xclip" if name == "xclip" else None,
    )

    async def ok_daemon(*argv: str, **_kw) -> int:
        xclip_calls.append(list(argv))
        return 0

    monkeypatch.setattr(clip_mod, "_write_daemon_stdin", ok_daemon)
    c_x11 = GnomeClipboard(runner=xclip_runner)
    assert await c_x11.read() == "from-x11-clip"
    await c_x11.copy_text("x11-write")
    assert ["xclip", "-selection", "clipboard", "-o"] in xclip_calls
    assert ["xclip", "-selection", "clipboard", "-i"] in xclip_calls


async def test_gnome_window_manager_mutter_workarea_and_review_edge_cases():
    """Verify Mutter DisplayConfig tiling, active() type filter, partial set_state, and ws bounds."""
    from dbus_fast import Variant

    windows_data = [
        {
            "id": 300,
            "title": "Top Bar",
            "wm_class": "gnome-shell",
            "focus": True,
            "workspace": 0,
            "window_type": 2,  # DOCK/panel: must be ignored by active()!
        },
        {
            "id": 101,
            "title": "Editor",
            "wm_class": "org.gnome.TextEditor",
            "focus": False,
            "minimized": False,
            "maximized": 0,
            "fullscreen": False,
            "workspace": 0,
            "window_type": 0,
            "x": 80,
            "y": 80,
            "width": 900,
            "height": 700,
            # Standard Window Calls Details: NO "area" or "workarea" field!
        },
    ]

    eval_scripts: list[str] = []

    def handler(msg) -> _FakeReply:
        if msg.interface == "org.gnome.Shell.Extensions.Windows":
            if msg.member == "List":
                return _FakeReply(body=[json.dumps(windows_data)])
            if msg.member == "Details":
                wid = msg.body[0]
                for w in windows_data:
                    if w["id"] == wid:
                        return _FakeReply(body=[json.dumps(w)])
                return _FakeReply(
                    message_type=MessageType.ERROR, body=["Window not found"]
                )
            if msg.member in ("Maximize", "Unmaximize", "Activate", "MoveResize"):
                return _FakeReply(body=[])
            if msg.member == "Minimize":
                # Simulate partial Window Calls support (Maximize ok, Minimize missing)
                return _FakeReply(
                    message_type=MessageType.ERROR,
                    error_name="org.freedesktop.DBus.Error.UnknownMethod",
                    body=["No such method Minimize"],
                )
        if (
            msg.interface == "org.gnome.Mutter.DisplayConfig"
            and msg.member == "GetCurrentState"
        ):
            # Simulate a 16:10 1920x1200 primary laptop display (eDP-1) at scale 1.0
            monitors = [
                [
                    ["eDP-1", "BOE", "0x01", "001"],
                    [
                        [
                            "1920x1200@60",
                            1920,
                            1200,
                            60.0,
                            1.0,
                            [1.0, 2.0],
                            {"is-current": Variant("b", True)},
                        ]
                    ],
                    {},
                ]
            ]
            logical_monitors = [
                [0, 0, 1.0, 0, True, [["eDP-1", "BOE", "0x01", "001"]], {}]
            ]
            return _FakeReply(body=[1, monitors, logical_monitors, {}])
        if msg.member == "Eval":
            script = msg.body[0]
            eval_scripts.append(script)
            if (
                "get_work_area_current_monitor" in script
                or "get_n_workspaces" in script
            ):
                # Stock Wayland: Eval disabled -> returns (False, "")
                return _FakeReply(body=[False, ""])
            return _FakeReply(body=[True, json.dumps({"ok": True})])
        return _FakeReply(
            message_type=MessageType.ERROR,
            error_name="org.freedesktop.DBus.Error.UnknownMethod",
            body=["unknown"],
        )

    bus = _FakeDbus(handler)
    wm = GnomeWindowManager(bus=bus)  # type: ignore[arg-type]

    # 1. active() skips focused window_type != 0 panel
    assert await wm.active() is None

    # 2. tile() without Details["area"] or Eval uses Mutter DisplayConfig 1920x1200 - 32px top bar!
    await wm.tile("101", "left")
    move_calls = [c[3] for c in bus.calls if c[2] == "MoveResize"]
    assert move_calls == [[101, 0, 32, 960, 1168]]

    # 3. set_state(maximized=True, minimized=True): Maximize handled via WC, Minimize falls back to Eval!
    eval_scripts.clear()
    await wm.set_state("101", maximized=True, minimized=True)
    assert len(eval_scripts) == 1
    assert "let minVal = true;" in eval_scripts[0]
    assert "let maxVal = null;" in eval_scripts[0]

    # 4. move_to_desktop() on Window Calls path validates upper workspace bound (max_used=0 -> 2 workspaces)
    with pytest.raises(ValueError, match="only 2 available"):
        await wm.move_to_desktop("101", 5)


def test_no_kde_imports_in_gnome_package():
    """Ensure `vesper.backends.gnome` never imports from `vesper.backends.kde`."""
    import ast

    gnome_dir = (
        Path(__file__).resolve().parents[1] / "src" / "vesper" / "backends" / "gnome"
    )
    for py_file in sorted(gnome_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "kde" not in alias.name.split("."), (
                        f"{py_file.name} imports {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert "kde" not in mod.split("."), f"{py_file.name} imports from {mod}"


async def test_gnome_backend_end_to_end_with_langchain_agent(
    tmp_path: Path, monkeypatch
):
    """Verify GNOME adapters execute cleanly through LangChainBackend + tools_for_profile."""
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "Pictures").mkdir()
    calls: list[list[str]] = []

    async def fake_runner(
        *argv: str, timeout: float = 5.0, stdin: bytes | None = None
    ) -> tuple[int, str, str]:
        calls.append(list(argv))
        if argv[:2] == ("wpctl", "get-volume"):
            return 0, "Volume: 0.40\n", ""
        if argv[:2] == ("brightnessctl", "-m"):
            return 0, "intel_backlight,backlight,100,50%,200\n", ""
        if argv[:1] == ("gnome-screenshot",):
            out = Path(argv[argv.index("-f") + 1])
            out.write_bytes(b"PNG")
            return 0, "", ""
        return 0, "", ""

    windows_data = [
        {
            "id": 101,
            "title": "Docs - Firefox",
            "wm_class": "firefox",
            "focus": True,
            "minimized": False,
            "maximized": 0,
            "fullscreen": False,
            "workspace": 0,
            "window_type": 0,
        }
    ]

    def dbus_handler(msg) -> _FakeReply:
        if msg.member == "List":
            return _FakeReply(body=[json.dumps(windows_data)])
        if msg.member == "Activate":
            return _FakeReply(body=[])
        return _FakeReply(
            message_type=MessageType.ERROR,
            error_name="org.freedesktop.DBus.Error.UnknownMethod",
            body=["unknown"],
        )

    fake_dbus = _FakeDbus(dbus_handler)
    wm = GnomeWindowManager(bus=fake_dbus)  # type: ignore[arg-type]

    db = Db(tmp_path / "vesper.db")
    conn = await aiosqlite.connect(tmp_path / "checkpoints.sqlite")
    try:
        await db.open()
        cfg = Config(state_dir=tmp_path, data_dir=tmp_path)
        cfg.files.allowed_roots = [str(tmp_path)]
        bus = EventBus()
        sm = StateMachine(bus)
        prompts = Prompts(bus, sm)
        recents = RecentIndex(
            db,
            roots=cfg.files.allowed_roots,
            deny_paths=[],
            deny_names=[],
            xbel_path=tmp_path / "none.xbel",
        )
        store = EntityStore(
            apps=AppIndex(
                app_dirs=[], desktop_override="GNOME", recent_ids_fn=recents.recent_ids
            ),
            files=FileIndex(
                db,
                roots=cfg.files.allowed_roots,
                deny_paths=[],
                deny_names=[],
                recent_ids_fn=recents.recent_ids,
            ),
            music=MusicIndex(
                music_dirs=[],
                video_dirs=[],
                allowed_roots=cfg.files.allowed_roots,
                deny_paths=[],
                deny_names=[],
            ),
            bookmarks=BookmarkIndex(enabled=False),
            recents=recents,
        )

        desk, backends = select_backend(
            env_desktop="ubuntu:GNOME",
            runner=fake_runner,
            has_backlight=True,
            windows=wm,
        )
        assert desk == "gnome"

        reg = Registry()
        register_system_handlers(reg, backends, store, cfg)
        register_window_handlers(reg, backends)
        missing = reg.apply_backend(backends)
        assert missing == []

        disp = Dispatcher(reg, prompts, bus, AuditLog(db), UndoLog(db))
        tools = tools_for_profile(reg, disp, "core")
        tool_names = {t.name for t in tools}
        assert {
            "volume_set",
            "brightness_set",
            "screenshot_take",
            "windows_list",
            "window_focus",
        } <= tool_names

        saver = AsyncSqliteSaver(conn)
        await saver.setup()
        script = ScriptedModel(
            script=[
                'tool:volume_set:{"level": 65}',
                'tool:brightness_set:{"level": 70}',
                'tool:screenshot_take:{"mode": "active"}',
                "tool:windows_list:{}",
                "say:Done on GNOME.",
            ]
        )
        backend = LangChainBackend(cfg, tools, saver, llm=script)
        events = [ev async for ev in backend.run("t-gnome-lc", "set up my desktop")]

        tool_ends = [ev for ev in events if ev.type is EventType.TOOL_FINISHED]
        answers = [ev for ev in events if ev.type is EventType.ANSWER]
        assert len(tool_ends) == 4
        assert all(ev.data.get("ok") is True for ev in tool_ends)
        assert len(answers) == 1 and answers[0].data["text"] == "Done on GNOME."

        assert [
            "wpctl",
            "set-volume",
            "-l",
            "1.0",
            "@DEFAULT_AUDIO_SINK@",
            "65%",
        ] in calls
        assert ["brightnessctl", "set", "70%"] in calls
        assert any(c[:3] == ["gnome-screenshot", "-w", "-f"] for c in calls)
        assert any(c[2] == "List" for c in fake_dbus.calls)
    finally:
        await db.close()
        await conn.close()
