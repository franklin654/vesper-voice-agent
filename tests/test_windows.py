"""Tests for Phase 2 Step 6: WindowManager, handlers, live slot resolution, undo, and untrusted taint."""

import asyncio
import contextlib
import statistics
import sys
import time

import pytest

from vesper.backends.base import Geometry, Win
from vesper.backends.fake import FakeWindowManager
from vesper.backends.kde.windows import KWinWindowManager, normalize_tile_side
from vesper.backends.select import select_backend
from vesper.bus import EventBus
from vesper.db import Db
from vesper.handlers.audit import AuditLog
from vesper.handlers.ctx import Turn
from vesper.handlers.dispatcher import Dispatcher
from vesper.handlers.registry import Registry
from vesper.handlers.undo import UndoLog
from vesper.handlers.windows import (
    display_app_name,
    register_window_handlers,
    register_window_slot_resolver,
)
from vesper.prompts import Prompts
from vesper.protocol import EventType as T
from vesper.protocol import State
from vesper.router.intents import (
    COMMAND_SESSION_INTENT_FILES,
    FILE_INTENT_FILES,
    SCHEDULER_INTENT_FILES,
    SYSTEM_HANDLER_INTENT_FILES,
    load_intents,
)
from vesper.router.slots import Ambiguous, Resolved, Unresolved, default_slot_registry
from vesper.router.tier1 import Tier1Router
from vesper.state import StateMachine


def _sample_windows() -> list[Win]:
    return [
        Win(
            id="{w-ff-1}",
            title="Budget - Mozilla Firefox",
            app="firefox",
            active=True,
            desktop=1,
        ),
        Win(
            id="{w-ff-2}",
            title="Docs - Mozilla Firefox",
            app="firefox",
            active=False,
            desktop=1,
        ),
        Win(
            id="{w-term}",
            title="bash — Konsole",
            app="org.kde.konsole",
            active=False,
            desktop=1,
        ),
    ]


async def _make_window_env(
    tmp_path,
    *,
    windows: list[Win] | None = None,
    desktop: str = "KDE",
    replies: list[str] | None = None,
):
    db = Db(tmp_path / "vesper.db")
    await db.open()
    bus = EventBus()
    sm = StateMachine(bus)
    sm.set(State.THINKING, "test", reason="unit_test")
    reply_iter = iter(replies or [])

    async def _reply(_turn_id: str) -> str | None:
        return next(reply_iter, None)

    prompts = Prompts(bus, sm, listen_reply=_reply if replies is not None else None)
    wm = FakeWindowManager(
        windows if windows is not None else _sample_windows(),
        geometries={
            "{w-ff-1}": Geometry(120, 80, 900, 700),
            "{w-ff-2}": Geometry(200, 120, 800, 600),
            "{w-term}": Geometry(50, 50, 700, 500),
        },
    )
    _desk, backends = select_backend(env_desktop=desktop, windows=wm)

    reg = Registry()
    register_window_handlers(reg, backends)
    missing = reg.apply_backend(backends)
    disp = Dispatcher(reg, prompts, bus, AuditLog(db), UndoLog(db))

    sreg = default_slot_registry()
    register_window_slot_resolver(sreg, backends)
    return db, reg, disp, wm, bus, sreg, missing


def test_display_app_name_and_tile_side_normalization():
    assert display_app_name("firefox") == "Firefox"
    assert display_app_name("org.kde.konsole") == "Konsole"
    assert display_app_name("code_code") == "VS Code"
    assert display_app_name("org.kde.kate") == "Kate"
    assert normalize_tile_side("top left") == "top-left"
    assert normalize_tile_side("BOTTOM_RIGHT") == "bottom-right"
    with pytest.raises(ValueError):
        normalize_tile_side("diagonal")


async def test_live_window_slot_resolution_ambiguity_and_this_window(tmp_path):
    db, _reg, _disp, wm, _bus, sreg, _missing = await _make_window_env(tmp_path)
    try:
        from vesper.router.slots import SlotSpec

        spec = SlotSpec(type="window")

        # Active window pronouns
        for phrase in ("this window", "it", "the window"):
            out = await sreg.resolve(phrase, spec)
            assert isinstance(out, Resolved) and out.value == "{w-ff-1}"

        # Category alias ("the terminal" -> Konsole)
        out_term = await sreg.resolve("the terminal", spec)
        assert isinstance(out_term, Resolved) and out_term.value == "{w-term}"

        # Title match ("the budget one" -> Budget - Mozilla Firefox)
        out_budget = await sreg.resolve("the budget one", spec)
        assert isinstance(out_budget, Resolved) and out_budget.value == "{w-ff-1}"

        # Ambiguous ("firefox" matches 2 Firefox windows)
        out_ff = await sreg.resolve("firefox", spec)
        assert isinstance(out_ff, Ambiguous)
        assert len(out_ff.candidates) == 2
        labels = [c["label"] for c in out_ff.candidates]
        assert "Firefox: Budget - Mozilla Firefox" in labels
        assert "Firefox: Docs - Mozilla Firefox" in labels

        # Live resolution (never cached): once w-ff-2 is closed, "firefox" resolves uniquely
        await wm.close("{w-ff-2}")
        out_ff2 = await sreg.resolve("firefox", spec)
        assert isinstance(out_ff2, Resolved) and out_ff2.value == "{w-ff-1}"

        # Unknown window -> Unresolved
        out_none = await sreg.resolve("nonexistent-app-xyz", spec)
        assert isinstance(out_none, Unresolved)
    finally:
        await db.close()


async def test_window_close_confirmation_text_and_refusal(tmp_path):
    # First decline confirmation
    db, _reg, disp, wm, bus, _sreg, _missing = await _make_window_env(
        tmp_path, replies=["no"]
    )
    try:
        res = await disp.call("window.close", {"window_id": "{w-ff-1}"}, Turn(id="t-1"))
        assert not res.ok and "not confirmed" in res.summary
        assert "{w-ff-1}" not in wm.closed_ids
        confirms = [e for e in bus._history if e.type is T.CONFIRM_REQUEST]
        assert len(confirms) == 1
        assert confirms[0].data["text"] == 'Close Firefox: "Budget - Mozilla Firefox"?'
    finally:
        await db.close()

    # Now confirm
    db2, _reg2, disp2, wm2, _bus2, _sreg2, _missing2 = await _make_window_env(
        tmp_path / "ok", replies=["yes"]
    )
    try:
        res2 = await disp2.call(
            "window.close", {"window_id": "{w-ff-1}"}, Turn(id="t-2")
        )
        assert res2.ok and "Closed Firefox" in res2.summary
        assert "{w-ff-1}" in wm2.closed_ids
    finally:
        await db2.close()


async def test_window_state_tile_desktop_and_undo_inverses(tmp_path):
    db, _reg, disp, wm, _bus, _sreg, _missing = await _make_window_env(tmp_path)
    try:
        orig_geom = await wm.geometry("{w-ff-1}")
        assert orig_geom == Geometry(120, 80, 900, 700)

        # Tile left -> undo restores original geometry & un-maximized state
        t1 = Turn(id="t-tile", session_id="s-1")
        r_tile = await disp.call(
            "window.tile", {"window_id": "{w-ff-1}", "side": "left"}, t1
        )
        assert r_tile.ok and r_tile.inverse is not None
        assert await wm.geometry("{w-ff-1}") == Geometry(0, 0, 960, 1080)

        r_undo = await disp.undo.last(
            "s-1", disp, Turn(id="t-undo-1", session_id="s-1")
        )
        assert r_undo.ok
        assert await wm.geometry("{w-ff-1}") == orig_geom

        # Minimize -> undo restores un-minimized
        r_min = await disp.call(
            "window.minimize",
            {"window_id": "{w-term}"},
            Turn(id="t-min", session_id="s-1"),
        )
        assert r_min.ok
        term_now = next(w for w in await wm.list() if w.id == "{w-term}")
        assert term_now.minimized is True

        r_undo2 = await disp.undo.last(
            "s-1", disp, Turn(id="t-undo-2", session_id="s-1")
        )
        assert r_undo2.ok
        term_after = next(w for w in await wm.list() if w.id == "{w-term}")
        assert term_after.minimized is False

        # Move to desktop 2 -> undo returns to desktop 1
        r_desk = await disp.call(
            "window.move_to_desktop",
            {"window_id": "{w-ff-1}", "desktop": 2},
            Turn(id="t-desk", session_id="s-1"),
        )
        assert r_desk.ok
        assert next(w for w in await wm.list() if w.id == "{w-ff-1}").desktop == 2

        r_undo3 = await disp.undo.last(
            "s-1", disp, Turn(id="t-undo-3", session_id="s-1")
        )
        assert r_undo3.ok
        assert next(w for w in await wm.list() if w.id == "{w-ff-1}").desktop == 1
    finally:
        await db.close()


async def test_stale_window_id_returns_gone_message(tmp_path):
    db, _reg, disp, _wm, _bus, _sreg, _missing = await _make_window_env(
        tmp_path, replies=["yes"]
    )
    try:
        for tool, args in [
            ("window.focus", {"window_id": "{stale-999}"}),
            ("window.maximize", {"window_id": "{stale-999}"}),
            ("window.tile", {"window_id": "{stale-999}", "side": "right"}),
            ("window.close", {"window_id": "{stale-999}"}),
        ]:
            res = await disp.call(tool, args, Turn(id=f"t-{tool}"))
            assert not res.ok and res.summary == "That window is gone"
    finally:
        await db.close()


async def test_windows_list_marks_saw_untrusted_so_following_maximize_confirms(
    tmp_path,
):
    db, _reg, disp, wm, bus, _sreg, _missing = await _make_window_env(
        tmp_path, replies=["no"]
    )
    try:
        turn = Turn(id="t-untrusted")
        assert turn.saw_untrusted is False

        r_list = await disp.call("windows.list", {}, turn)
        assert r_list.ok
        assert turn.saw_untrusted is True

        # Following reversible window.maximize in the SAME turn must ask confirmation!
        r_max = await disp.call("window.maximize", {"window_id": "{w-ff-1}"}, turn)
        assert not r_max.ok and "not confirmed" in r_max.summary
        assert any(e.type is T.CONFIRM_REQUEST for e in bus._history)
        ff = next(w for w in await wm.list() if w.id == "{w-ff-1}")
        assert ff.maximized is False
    finally:
        await db.close()


async def test_window_intents_validate_and_route_ambiguity(tmp_path):
    db, reg, disp, wm, bus, sreg, _missing = await _make_window_env(
        tmp_path, replies=["2"]
    )
    try:
        # Load only windows.yaml (skipping system & step 3 intents not registered here)
        intents = load_intents(
            None,
            reg,
            sreg,
            skip_files=SYSTEM_HANDLER_INTENT_FILES
            | FILE_INTENT_FILES
            | SCHEDULER_INTENT_FILES
            | COMMAND_SESSION_INTENT_FILES
            | frozenset({"system.yaml"}),
        )
        router = Tier1Router(intents, sreg, disp.prompts, bus)
        turn = Turn(id="t-route", utterance="switch to firefox")
        dec = await router.route(turn)
        assert dec.tier == 1 and dec.intent == "window.focus"
        assert dec.args["window_id"] == "{w-ff-2}"
        assert any(e.type is T.CANDIDATES for e in bus._history)

        res = await disp.call(dec.handler_id, dec.args, turn)
        assert res.ok
        active = await wm.active()
        assert active is not None and active.id == "{w-ff-2}"
    finally:
        await db.close()


async def test_unsupported_desktop_hides_window_tools(tmp_path):
    db, reg, disp, _wm, _bus, _sreg, missing = await _make_window_env(
        tmp_path, desktop="sway"
    )
    try:
        assert "windows.list" in missing
        assert "window.close" in missing
        assert reg.agent_tools_for_profile("core") == []
        res = await disp.call("windows.list", {}, Turn(id="t-sway"))
        assert not res.ok and "isn't supported on this desktop" in res.summary
    finally:
        await db.close()


@pytest.mark.laptop
async def test_laptop_kwin_latency_lifecycle_and_popup_non_focus():
    """Live Plasma 6 Wayland checks: 50-call latency, disposable window ops, and popup non-focus."""
    wm = KWinWindowManager()
    try:
        # 1. 50-call read latency benchmark (list + active)
        lat_ms: list[float] = []
        failures = 0
        for i in range(50):
            t0 = time.perf_counter()
            try:
                if i % 2 == 0:
                    await wm.list()
                else:
                    await wm.active()
            except Exception:  # noqa: BLE001
                failures += 1
            else:
                lat_ms.append((time.perf_counter() - t0) * 1000.0)
        assert failures == 0
        lat_ms.sort()
        p50 = statistics.median(lat_ms)
        p95 = lat_ms[int(0.95 * len(lat_ms))]
        assert p95 < 150.0, f"KWin p95={p95:.1f}ms exceeded 150ms (p50={p50:.1f}ms)"

        # 2. Disposable Qt test window: verify list, geometry, minimize, tile, restore, close
        before_active = await wm.active()
        test_title = "Vesper KWin Test Window"
        helper_code = (
            "import sys\n"
            "from PySide6.QtWidgets import QApplication, QLabel\n"
            "app = QApplication(sys.argv)\n"
            f"w = QLabel({test_title!r})\n"
            f"w.setWindowTitle({test_title!r})\n"
            "w.resize(360, 220)\n"
            "w.show()\n"
            "sys.exit(app.exec())\n"
        )
        proc = await asyncio.create_subprocess_exec(sys.executable, "-c", helper_code)
        win_id: str | None = None
        try:
            for _ in range(30):
                wins = await wm.list()
                match = [w for w in wins if w.title == test_title]
                if match:
                    win_id = match[0].id
                    break
                await asyncio.sleep(0.1)
            assert win_id is not None, "Disposable Qt window did not appear in KWin"

            g0 = await wm.geometry(win_id)
            assert g0.width > 0 and g0.height > 0

            await wm.set_state(win_id, minimized=True)
            await asyncio.sleep(0.1)
            cur = next(w for w in await wm.list() if w.id == win_id)
            assert cur.minimized is True

            await wm.set_state(win_id, minimized=False)
            await wm.tile(win_id, "left")
            await asyncio.sleep(0.15)
            await wm.set_geometry(win_id, g0)
            await wm.close(win_id)
            await asyncio.wait_for(proc.wait(), timeout=3.0)
        finally:
            if proc.returncode is None:
                proc.terminate()
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(proc.wait(), timeout=2.0)

        # Restore focus to user's original window if it changed
        if before_active is not None:
            with contextlib.suppress(Exception):
                await wm.focus(before_active.id)
                await asyncio.sleep(0.1)

        # 3. Popup non-focus check (ADR 0002): popup must not steal active()
        active_before_popup = await wm.active()
        popup_code = (
            "import sys\n"
            "from PySide6.QtCore import Qt\n"
            "from PySide6.QtWidgets import QApplication, QLabel\n"
            "app = QApplication(sys.argv)\n"
            "w = QLabel('Vesper Popup')\n"
            "w.setWindowTitle('Vesper Popup')\n"
            "w.setWindowFlags(Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint | Qt.WindowType.Tool | Qt.WindowType.WindowDoesNotAcceptFocus)\n"
            "w.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)\n"
            "w.resize(300, 60)\n"
            "w.show()\n"
            "sys.exit(app.exec())\n"
        )
        p_proc = await asyncio.create_subprocess_exec(sys.executable, "-c", popup_code)
        try:
            await asyncio.sleep(0.4)
            active_during_popup = await wm.active()
            assert active_during_popup is not None
            assert active_during_popup.title != "Vesper Popup"
            if active_before_popup is not None:
                assert active_during_popup.id == active_before_popup.id
        finally:
            p_proc.terminate()
            with contextlib.suppress(Exception):
                await asyncio.wait_for(p_proc.wait(), timeout=2.0)
    finally:
        await wm.aclose()
