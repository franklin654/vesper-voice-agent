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
    assert ["brightnessctl", "set", "10%-"] in [c[0] for c in calls]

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

    assert b.apps is not None
    await b.apps.launch_desktop("/usr/share/applications/org.gnome.Nautilus.desktop")
    assert any("gio" in c[0] for c in calls)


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
    monkeypatch.setattr(br_mod, "_SYSFS_BACKLIGHT", bl, raising=False)
    # Direct Path patch on the module function
    orig_path = br_mod.Path

    def _fake_path(p):
        if str(p) == "/sys/class/backlight":
            return bl
        return orig_path(p)

    monkeypatch.setattr(br_mod, "Path", _fake_path)
    assert br_mod._sysfs_backlight_device() == ("amdgpu_bl2", 655, 65535)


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
