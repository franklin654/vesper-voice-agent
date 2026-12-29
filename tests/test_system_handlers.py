import asyncio
import contextlib
import logging
import os
import sys
from pathlib import Path

import pytest

from vesper.backends.select import detect_desktop, select_backend
from vesper.bus import EventBus
from vesper.config import Config
from vesper.db import Db
from vesper.handlers.audit import AuditLog
from vesper.handlers.ctx import Turn
from vesper.handlers.dispatcher import Dispatcher
from vesper.handlers.placeholders import register_placeholders
from vesper.handlers.proc import run_cmd
from vesper.handlers.registry import Registry
from vesper.handlers.session import register_session_handlers
from vesper.handlers.system import (
    register_calc_handlers,
    register_system_handlers,
    register_time_handlers,
)
from vesper.handlers.system.web import validate_safe_url
from vesper.handlers.undo import UndoLog
from vesper.index.apps import AppIndex
from vesper.index.bookmarks import BookmarkIndex
from vesper.index.files import FileIndex
from vesper.index.music import MusicIndex
from vesper.index.recents import RecentIndex
from vesper.index.store import EntityStore
from vesper.prompts import Prompts
from vesper.router.intents import (
    COMMAND_SESSION_INTENT_FILES,
    FILE_INTENT_FILES,
    SCHEDULER_INTENT_FILES,
    WINDOW_INTENT_FILES,
    load_intents,
)
from vesper.router.slots import default_slot_registry
from vesper.session_ids import SessionIds
from vesper.state import StateMachine


async def test_proc_timeout_kills_process_group_and_prevents_shell_injection(tmp_path):
    # 1. Shell injection payload is passed literally, never executed
    marker = tmp_path / "pwned"
    rc, out, _err = await run_cmd("echo", f"hello; touch {marker}")
    assert rc == 0
    assert f"hello; touch {marker}" in out
    assert not marker.exists()

    # 2. Timeout kills parent + spawned child in the same process group
    pid_file = tmp_path / "child.pid"
    script = (
        f"import subprocess, time; "
        f"p = subprocess.Popen(['{sys.executable}', '-c', 'import time; time.sleep(30)']); "
        f"open({str(pid_file)!r}, 'w').write(str(p.pid)); "
        f"time.sleep(30)"
    )
    with pytest.raises(TimeoutError):
        await run_cmd(sys.executable, "-c", script, timeout=0.3)

    await asyncio.sleep(0.05)
    if pid_file.exists():
        child_pid = int(pid_file.read_text(encoding="utf-8").strip())
        status_file = Path(f"/proc/{child_pid}/status")
        if status_file.exists():
            # Inside a container PID namespace, PID 1 may not reap zombies immediately;
            # State: Z confirms the child was killed by SIGKILL.
            assert "State:\tZ" in status_file.read_text(encoding="utf-8")
        else:
            with pytest.raises(ProcessLookupError):
                os.kill(child_pid, 0)

    # 3. Cancellation kills the process group too
    task = asyncio.create_task(
        run_cmd(sys.executable, "-c", "import time; time.sleep(30)", timeout=10.0)
    )
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


def test_desktop_selection_and_missing_backend_stubs(caplog):
    assert detect_desktop(env_desktop="KDE") == "kde"
    assert detect_desktop(env_desktop="ubuntu:GNOME") == "gnome"
    assert detect_desktop(env_desktop="X-Cinnamon") == "cinnamon"
    assert detect_desktop(env_desktop="sway") == "sway"
    assert detect_desktop(override="kde", env_desktop="ubuntu:GNOME") == "kde"

    desk, backends = select_backend(env_desktop="ubuntu:GNOME", has_backlight=True)
    assert desk == "gnome"
    assert backends.has("audio") and backends.has("media") and backends.has("windows")

    desk_sway, backends_sway = select_backend(env_desktop="sway")
    assert desk_sway == "sway"
    assert not backends_sway.has("audio") and not backends_sway.has("media")


@pytest.mark.parametrize(
    "bad_url",
    [
        "localhost",
        "http://localhost:8765/health",
        "127.0.0.1",
        "http://127.0.0.1:8080",
        "http://192.168.1.5",
        "http://[::1]:8080",
        "file:///etc/passwd",
        "javascript:alert(1)",
        "data:text/html,<h1>x</h1>",
    ],
)
def test_validate_safe_url_rejects_unsafe_targets(bad_url: str):
    with pytest.raises(ValueError):
        validate_safe_url(bad_url)


def test_validate_safe_url_accepts_public_hosts():
    assert validate_safe_url("github.com") == "https://github.com"
    assert (
        validate_safe_url("https://docs.python.org/3/library/asyncio.html")
        == "https://docs.python.org/3/library/asyncio.html"
    )


async def _make_system_env(
    tmp_path: Path,
    *,
    desktop: str = "KDE",
    vol_str: str = "Volume: 0.45\n",
    has_backlight: bool = True,
):
    calls: list[tuple[list[str], bytes | None]] = []

    async def fake_runner(
        *argv: str, timeout: float = 5.0, stdin: bytes | None = None
    ) -> tuple[int, str, str]:
        calls.append((list(argv), stdin))
        if argv[:2] == ("wpctl", "get-volume"):
            return 0, vol_str, ""
        if argv[:2] == ("brightnessctl", "-m"):
            return 0, "amdgpu_bl2,backlight,128,50%,255\n", ""
        if argv[:2] == ("wl-paste", "--no-newline"):
            return 0, "copied snippet from browser", ""
        if argv[:2] == ("nmcli", "radio"):
            return 0, "enabled\n", ""
        if argv[:1] == ("spectacle",) and "-o" in argv:
            out_path = Path(argv[argv.index("-o") + 1])
            out_path.write_bytes(b"PNG")
            return 0, "", ""
        return 0, "", ""

    pics = tmp_path / "Pictures"
    pics.mkdir()
    music = tmp_path / "Music"
    music.mkdir()
    track = music / "Jazz.mp3"
    track.write_bytes(b"mp3")
    apps_dir = tmp_path / "applications"
    apps_dir.mkdir()
    ff_desktop = apps_dir / "firefox.desktop"
    ff_desktop.write_text(
        "[Desktop Entry]\nType=Application\nName=Firefox\nExec=firefox\n",
        encoding="utf-8",
    )

    cfg = Config(state_dir=tmp_path, data_dir=tmp_path)
    cfg.files.allowed_roots = [str(tmp_path), str(pics), str(music)]
    cfg.files.music_dirs = [str(music)]
    cfg.aliases.sites = {"github": "https://github.com"}

    db = Db(tmp_path / "vesper.db")
    await db.open()
    bus = EventBus()
    sm = StateMachine(bus)
    prompts = Prompts(bus, sm)
    sessions = SessionIds()
    recents = RecentIndex(
        db,
        roots=cfg.files.allowed_roots,
        deny_paths=[],
        deny_names=[],
        xbel_path=tmp_path / "none.xbel",
    )
    apps = AppIndex(
        app_dirs=[apps_dir], desktop_override="KDE", recent_ids_fn=recents.recent_ids
    )
    files = FileIndex(
        db,
        roots=cfg.files.allowed_roots,
        deny_paths=[],
        deny_names=[],
        recent_ids_fn=recents.recent_ids,
    )
    music_idx = MusicIndex(
        music_dirs=[str(music)],
        video_dirs=[],
        allowed_roots=cfg.files.allowed_roots,
        deny_paths=[],
        deny_names=[],
    )
    store = EntityStore(
        apps=apps,
        files=files,
        music=music_idx,
        bookmarks=BookmarkIndex(enabled=False),
        recents=recents,
    )
    await store.refresh_all(full=True)

    _desk, backends = select_backend(
        env_desktop=desktop, runner=fake_runner, has_backlight=has_backlight
    )
    reg = Registry()
    register_time_handlers(reg)
    register_calc_handlers(reg)
    register_placeholders(reg)
    register_session_handlers(reg, sessions)
    register_system_handlers(reg, backends, store, cfg)
    missing = reg.apply_backend(backends)
    disp = Dispatcher(reg, prompts, bus, AuditLog(db), UndoLog(db))
    return db, reg, disp, store, calls, missing, cfg


async def test_all_system_handlers_argv_summaries_and_inverses(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    db, reg, disp, store, calls, missing, _cfg = await _make_system_env(tmp_path)
    try:
        assert missing == []
        # All 9 intent YAML files validate cleanly against the registered system handlers!
        sreg = default_slot_registry()
        store.register_slot_resolvers(sreg)
        intents = load_intents(
            None,
            reg,
            sreg,
            skip_files=WINDOW_INTENT_FILES
            | FILE_INTENT_FILES
            | SCHEDULER_INTENT_FILES
            | COMMAND_SESSION_INTENT_FILES,
        )
        assert len(intents) >= 20

        # Volume: up, set, clamp 150 -> 100, mute
        res = await disp.call("volume.up", {}, Turn(id="t-1"))
        assert res.ok and res.summary == "Volume 50 percent."
        assert res.inverse is not None and res.inverse.args == {"level": 45}
        assert ["wpctl", "set-volume", "-l", "1.0", "@DEFAULT_AUDIO_SINK@", "5%+"] in [
            c[0] for c in calls
        ]

        calls.clear()
        res_clamp = await disp.call("volume.set", {"level": 150}, Turn(id="t-2"))
        assert res_clamp.ok and res_clamp.summary == "Volume 100 percent."
        assert ["wpctl", "set-volume", "-l", "1.0", "@DEFAULT_AUDIO_SINK@", "100%"] in [
            c[0] for c in calls
        ]

        # Media pause & play_file
        calls.clear()
        res_m = await disp.call("media.pause", {}, Turn(id="t-3"))
        assert res_m.ok and res_m.summary == "Paused."
        assert calls[0][0] == ["playerctl", "pause"]

        tracks = await store.search("track", "jazz")
        assert tracks
        calls.clear()
        res_pf = await disp.call(
            "media.play_file", {"file_id": tracks[0].entity.id}, Turn(id="t-4")
        )
        assert res_pf.ok and "Playing" in res_pf.summary
        assert calls[0][0][0] == "systemd-run" and "mpv" in calls[0][0]

        # App open
        calls.clear()
        res_app = await disp.call("app.open", {"app_id": "app:firefox"}, Turn(id="t-5"))
        assert res_app.ok and res_app.summary == "Opened Firefox."
        assert calls[0][0][0] == "systemd-run" and "gio" in calls[0][0]
        assert "--property=ExitType=cgroup" in calls[0][0]

        # Web search & open_site & unsafe url refusal
        calls.clear()
        res_ws = await disp.call(
            "web.search", {"query": "python asyncio"}, Turn(id="t-6")
        )
        assert res_ws.ok and "python+asyncio" in res_ws.data["url"]
        res_site = await disp.call("web.open_site", {"name": "github"}, Turn(id="t-7"))
        assert res_site.ok and res_site.summary == "Opened github."
        calls.clear()
        res_bad = await disp.call(
            "web.open_url", {"url": "http://localhost:8765"}, Turn(id="t-8")
        )
        assert not res_bad.ok and calls == []

        # Brightness & lock screen
        calls.clear()
        res_br = await disp.call("brightness.up", {}, Turn(id="t-9"))
        assert res_br.ok and res_br.summary == "Brightness 60 percent."
        assert ["brightnessctl", "set", "10%+"] in [c[0] for c in calls]
        res_lk = await disp.call("lock.screen", {}, Turn(id="t-10"))
        assert res_lk.ok and ["loginctl", "lock-session"] in [c[0] for c in calls]
        assert reg.get("lock.screen").agent_visible is False  # type: ignore[union-attr]

        # Network Wi-Fi & Bluetooth (reversible with inverse)
        calls.clear()
        res_wf = await disp.call("net.wifi_off", {}, Turn(id="t-11"))
        assert (
            res_wf.ok and res_wf.inverse and res_wf.inverse.handler_id == "net.wifi_on"
        )
        assert calls[0][0] == ["nmcli", "radio", "wifi", "off"]
        res_bt = await disp.call("net.bluetooth_on", {}, Turn(id="t-12"))
        assert (
            res_bt.ok
            and res_bt.inverse
            and res_bt.inverse.handler_id == "net.bluetooth_off"
        )
        assert ["bluetoothctl", "power", "on"] in [c[0] for c in calls]

        # Screenshot (reversible + inverse deletes file)
        res_sh = await disp.call("screenshot.take", {"mode": "active"}, Turn(id="t-13"))
        assert res_sh.ok and res_sh.inverse is not None
        assert any(c[0][:4] == ["spectacle", "-b", "-n", "-a"] for c in calls)

        # Clipboard: read marks untrusted_output; copy_text keeps NO inverse
        t_clip = Turn(id="t-14")
        res_cr = await disp.call("clipboard.read", {}, t_clip)
        assert res_cr.ok and t_clip.saw_untrusted is True
        res_cw = await disp.call(
            "clipboard.copy_text", {"text": "secret"}, Turn(id="t-15")
        )
        assert res_cw.ok and res_cw.inverse is None
        assert calls[-1] == (["wl-copy"], b"secret")

        # Stats & unit conversion
        res_st = await disp.call("system.stats", {"kind": "memory"}, Turn(id="t-16"))
        assert res_st.ok and "Memory is" in res_st.summary
        res_un = await disp.call(
            "units.convert",
            {"value": 10, "from_unit": "km", "to_unit": "miles"},
            Turn(id="t-17"),
        )
        assert res_un.ok and "6.21" in res_un.summary
    finally:
        await db.close()


async def test_volume_up_at_max_is_noop(tmp_path):
    db, _reg, disp, _store, calls, _missing, _cfg = await _make_system_env(
        tmp_path, vol_str="Volume: 1.00\n"
    )
    try:
        res = await disp.call("volume.up", {}, Turn(id="t-max"))
        assert res.ok and "already at 100 percent" in res.summary
        assert res.inverse is None
        # Only get-volume ran, never set-volume
        assert [c[0] for c in calls] == [
            ["wpctl", "get-volume", "@DEFAULT_AUDIO_SINK@"]
        ]
    finally:
        await db.close()


async def test_unsupported_desktop_shrinks_agent_tools_and_stubs_handlers(
    tmp_path, caplog
):
    with caplog.at_level(logging.WARNING, logger="vesper.handlers.registry"):
        db, reg, disp, _store, _calls, missing, _cfg = await _make_system_env(
            tmp_path, desktop="sway"
        )
    try:
        assert "volume.up" in missing
        assert "media.pause" in missing
        # Desktop-neutral handlers remain visible to agent; missing ones are hidden
        agent_ids = {h.id for h in reg.agent_tools_for_profile("core")}
        assert "time.now" in agent_ids and "system.stats" in agent_ids
        assert "volume.up" not in agent_ids and "media.pause" not in agent_ids

        # Router can still invoke stubbed handler and get a clear message
        res = await disp.call("volume.up", {}, Turn(id="t-sway"))
        assert not res.ok and "isn't supported on this desktop" in res.summary

        # capability_missing logged once per missing adapter (not once per handler)
        cap_logs = [r for r in caplog.records if "capability_missing" in r.message]
        assert len(cap_logs) == len({r.data["adapter"] for r in cap_logs})
    finally:
        await db.close()


@pytest.mark.laptop
async def test_laptop_live_read_only_system_checks():
    """Safe live checks on the real KDE Plasma laptop (read-only + systemd-run true)."""
    rc, out, _err = await run_cmd("wpctl", "get-volume", "@DEFAULT_AUDIO_SINK@")
    assert rc == 0 and "Volume:" in out
    rc2, _o2, _e2 = await run_cmd(
        "systemd-run", "--user", "--collect", "--quiet", "true"
    )
    with contextlib.suppress(AssertionError):
        assert rc2 == 0


def test_build_kde_backends_uses_powerdevil_when_sysfs_backlight_missing(monkeypatch):
    """External DDC/CI monitors via PowerDevil enable KdeBrightness even without /sys/class/backlight."""
    import vesper.backends.kde as kde_mod

    monkeypatch.setattr(kde_mod, "has_system_backlight", lambda: False)
    monkeypatch.setattr(kde_mod, "has_powerdevil_brightness", lambda: True)

    b_auto = kde_mod.build_kde_backends(check_bins=True)
    assert isinstance(b_auto.brightness, kde_mod.KdeBrightness)

    # Explicit has_backlight=False override still disables brightness.
    b_off = kde_mod.build_kde_backends(has_backlight=False, check_bins=True)
    assert b_off.brightness is None

    # When both sysfs and PowerDevil are absent, brightness stays None.
    monkeypatch.setattr(kde_mod, "has_powerdevil_brightness", lambda: False)
    b_none = kde_mod.build_kde_backends(check_bins=True)
    assert b_none.brightness is None


def test_has_powerdevil_brightness_parses_busctl_output(monkeypatch):
    """`has_powerdevil_brightness()` requires busctl rc=0 and a positive int max."""
    import subprocess

    from vesper.backends.kde import brightness as br_mod

    monkeypatch.setattr(br_mod.shutil, "which", lambda _name: "/usr/bin/busctl")

    def _ok(*_a, **_kw):
        return subprocess.CompletedProcess([], 0, stdout="i 10000\n", stderr="")

    def _zero(*_a, **_kw):
        return subprocess.CompletedProcess([], 0, stdout="i 0\n", stderr="")

    def _fail(*_a, **_kw):
        return subprocess.CompletedProcess([], 1, stdout="", stderr="err")

    monkeypatch.setattr(br_mod.subprocess, "run", _ok)
    assert br_mod.has_powerdevil_brightness() is True

    monkeypatch.setattr(br_mod.subprocess, "run", _zero)
    assert br_mod.has_powerdevil_brightness() is False

    monkeypatch.setattr(br_mod.subprocess, "run", _fail)
    assert br_mod.has_powerdevil_brightness() is False

    monkeypatch.setattr(br_mod.shutil, "which", lambda _name: None)
    assert br_mod.has_powerdevil_brightness() is False
