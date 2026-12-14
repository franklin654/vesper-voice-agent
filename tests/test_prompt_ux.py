"""Regression tests for Step 14 pre-demo UX polish (Report §6 items #3 and #4)."""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import AsyncIterator

import pytest
from fastapi.testclient import TestClient

from vesper.api import build_app
from vesper.bus import EventBus
from vesper.config import Config
from vesper.prompts import Prompts
from vesper.protocol import Event, EventType, State
from vesper.state import StateMachine
from vesper.supervisor import Supervisor


async def _run_select(
    reply_text: str,
    options: list[dict] | None = None,
) -> dict | None:
    bus = EventBus()
    state = StateMachine(bus)
    state.set(State.THINKING, "t1")
    prompts = Prompts(bus, state)
    opts = options or [
        {"n": 1, "id": "opt1", "label": "budget-2025.xlsx"},
        {"n": 2, "id": "opt2", "label": "budget-2026.xlsx"},
        {"n": 3, "id": "opt3", "label": "brightness up"},
    ]
    task = asyncio.create_task(
        prompts.open("select", "t1", "Which one?", options=opts, expires_s=2.0)
    )
    await asyncio.sleep(0.01)
    matched = prompts.on_transcript(reply_text)
    if not matched:
        assert prompts.resolve(prompts.active.id if prompts.active else None, None)
    return await task


@pytest.mark.parametrize(
    ("phrase", "expected_id"),
    [
        ("1st", "opt1"),
        ("2nd", "opt2"),
        ("3rd", "opt3"),
        ("pick 2", "opt2"),
        ("select number one please", "opt1"),
        ("choose the second one", "opt2"),
        ("go with 3rd please", "opt3"),
        ("open option 2 thanks", "opt2"),
        ("brightness up", "opt3"),
        ("pick brightness up please", "opt3"),
        ("budget 2026", "opt2"),
    ],
)
async def test_select_accepts_ordinals_wrappers_and_unambiguous_labels(
    phrase: str, expected_id: str
):
    chosen = await _run_select(phrase)
    assert chosen is not None
    assert chosen["id"] == expected_id


async def test_select_ambiguous_label_does_not_guess():
    # Both opt1 and opt2 contain "budget" -> must NOT pick one arbitrarily
    chosen = await _run_select("budget")
    assert chosen is None


async def test_voice_loop_passes_bounded_timeout_and_emits_retry_hint():
    bus = EventBus()
    state = StateMachine(bus)
    state.set(State.THINKING, "t1")
    seen_budgets: list[float | None] = []
    replies = ["gibberish reply", "pick the second one"]

    async def _listen(_turn_id: str, *, timeout_s: float | None = None) -> str | None:
        seen_budgets.append(timeout_s)
        return replies.pop(0) if replies else None

    prompts = Prompts(bus, state, listen_reply=_listen)
    opts = [
        {"n": 1, "id": "a", "label": "alpha"},
        {"n": 2, "id": "b", "label": "beta"},
    ]
    chosen = await prompts.open(
        "select", "t1", "Pick one", options=opts, expires_s=15.0
    )
    assert chosen is not None and chosen["id"] == "b"
    assert len(seen_budgets) == 2
    assert seen_budgets[0] is not None and seen_budgets[0] <= 10.0
    assert seen_budgets[1] is not None and seen_budgets[1] <= 15.0
    assert any(
        ev.type is EventType.PARTIAL and "try again" in ev.data.get("text", "").lower()
        for ev in bus._history
    )


def test_api_unrecognized_typed_reply_emits_client_feedback(tmp_path):
    cfg = Config(state_dir=tmp_path)
    bus = EventBus()
    state = StateMachine(bus)
    prompts = Prompts(bus, state)

    class _NoopBackend:
        async def run(self, *_a, **_kw) -> AsyncIterator[Event]:
            yield Event(type=EventType.ANSWER, data={"text": "ok"})

    sup = Supervisor(cfg, bus, state, _NoopBackend())
    client = TestClient(
        build_app(cfg, bus, state, sup, "tok", lambda _c: None, prompts=prompts)
    )

    # Open a confirm prompt via an event loop task? Easier: test _handle directly
    # with a pending prompt in AWAITING_REPLY so we assert exact client queue feedback.
    async def _check():
        state.set(State.THINKING, "t1")
        q: asyncio.Queue[Event] = asyncio.Queue()
        task = asyncio.create_task(
            prompts.open("confirm", "t1", "Confirm?", expires_s=2.0)
        )
        await asyncio.sleep(0.01)
        from vesper.api import _handle
        from vesper.protocol import Command, CommandType

        _handle(
            Command(type=CommandType.SUBMIT_TEXT, data={"text": "banana"}),
            state,
            sup,
            lambda _c: None,
            prompts=prompts,
            client_queue=q,
        )
        assert not q.empty()
        ev = q.get_nowait()
        assert ev.type is EventType.ERROR
        assert ev.data["code"] == "unrecognized_reply"
        assert prompts.has_pending()
        assert prompts.on_transcript("no") is True
        assert await task is False

    asyncio.run(_check())
    assert client.get("/health").json()["ok"] is True


def test_popup_preserves_action_buttons_on_transcript_partial():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    PySide6 = pytest.importorskip("PySide6")
    _ = PySide6
    from PySide6.QtWidgets import QApplication

    from vesper.clients.popup.app import VesperOverlayClient

    app = QApplication.instance() or QApplication([])
    client = VesperOverlayClient(app, use_notify=False)
    try:
        client._on_message(
            json.dumps(
                {
                    "type": "candidates",
                    "seq": 1,
                    "data": {
                        "prompt_id": "p1",
                        "text": "Which budget file?",
                        "items": [
                            {"n": 1, "id": "f1", "label": "budget-2025.xlsx"},
                            {"n": 2, "id": "f2", "label": "budget-2026.xlsx"},
                        ],
                    },
                }
            )
        )
        client._on_message(
            json.dumps(
                {
                    "type": "state_changed",
                    "seq": 2,
                    "data": {"state": "AWAITING_REPLY", "reason": "select"},
                }
            )
        )
        assert client.popup.actions_box.isVisible()
        assert client.popup.actions_layout.count() == 2

        # Live partial & final transcripts must NOT wipe the candidate buttons
        client._on_message(
            json.dumps(
                {
                    "type": "transcript_partial",
                    "seq": 3,
                    "data": {"text": "pick number", "source": "local"},
                }
            )
        )
        assert client.popup.actions_box.isVisible()
        assert client.popup.actions_layout.count() == 2
        assert "pick number" in client.popup.status_label.text()

        client._on_message(
            json.dumps(
                {
                    "type": "transcript_final",
                    "seq": 4,
                    "data": {"text": "pick number two", "source": "local"},
                }
            )
        )
        assert client.popup.actions_box.isVisible()
        assert client.popup.actions_layout.count() == 2
        assert "pick number two" in client.popup.status_label.text()

        # Closing prompt clears buttons and status subtitle
        client._on_message(
            json.dumps(
                {
                    "type": "prompt_closed",
                    "seq": 5,
                    "data": {"prompt_id": "p1", "outcome": "resolved"},
                }
            )
        )
        assert not client.popup.actions_box.isVisible()
        assert not client.popup.status_label.isVisible()
    finally:
        client.tray.hide()
        client.popup.close()


# ---------------------------------------------------------------------------
# Pre-G2 desktop fixes: IndexRefresher order, apps.search, ranking & Vosk guards
# ---------------------------------------------------------------------------


async def test_index_refresher_runs_apps_before_files_and_immediately_in_loop(tmp_path):
    from vesper.db import Db
    from vesper.index.apps import AppIndex
    from vesper.index.bookmarks import BookmarkIndex
    from vesper.index.files import FileIndex
    from vesper.index.music import MusicIndex
    from vesper.index.recents import RecentIndex
    from vesper.index.refresher import IndexRefresher
    from vesper.index.store import EntityStore

    db = Db(tmp_path / "vesper.db")
    await db.open()
    try:
        bus = EventBus()
        recents = RecentIndex(
            db,
            roots=[str(tmp_path)],
            deny_paths=[],
            deny_names=[],
            xbel_path=tmp_path / "x.xbel",
        )
        store = EntityStore(
            apps=AppIndex(app_dirs=[], desktop_override="KDE"),
            files=FileIndex(db, roots=[str(tmp_path)], deny_paths=[], deny_names=[]),
            music=MusicIndex(
                music_dirs=[],
                video_dirs=[],
                allowed_roots=[str(tmp_path)],
                deny_paths=[],
                deny_names=[],
            ),
            bookmarks=BookmarkIndex(enabled=False),
            recents=recents,
        )
        order: list[str] = []

        async def _rec(name: str):
            order.append(name)

        store.apps.refresh = lambda **_kw: _rec("apps")  # type: ignore[method-assign]
        store.bookmarks.refresh = lambda **_kw: _rec("bookmarks")  # type: ignore[method-assign]
        store.recents.refresh = lambda **_kw: _rec("recents")  # type: ignore[method-assign]
        store.files.refresh = lambda **_kw: _rec("files")  # type: ignore[method-assign]
        store.music.refresh = lambda **_kw: _rec("music")  # type: ignore[method-assign]

        refresher = IndexRefresher(store, bus, startup_delay_s=60.0)
        assert await refresher.refresh_once(include_apps=True) is True
        assert order.index("apps") < order.index("files")

        # In loop(), apps refreshes immediately BEFORE startup_delay_s elapses
        order.clear()
        shutdown = asyncio.Event()
        task = asyncio.create_task(refresher.loop(shutdown))
        await asyncio.sleep(0.05)
        assert order == ["apps"]
        shutdown.set()
        await asyncio.wait_for(task, timeout=1.0)
    finally:
        await db.close()


async def test_apps_search_returns_canonical_desktop_id(tmp_path):
    from vesper.backends.select import select_backend
    from vesper.db import Db
    from vesper.handlers.audit import AuditLog
    from vesper.handlers.ctx import Turn
    from vesper.handlers.dispatcher import Dispatcher
    from vesper.handlers.registry import Registry
    from vesper.handlers.system.apps import register_app_handlers
    from vesper.handlers.undo import UndoLog
    from vesper.index.apps import AppIndex
    from vesper.index.bookmarks import BookmarkIndex
    from vesper.index.files import FileIndex
    from vesper.index.music import MusicIndex
    from vesper.index.recents import RecentIndex
    from vesper.index.store import EntityStore

    apps_dir = tmp_path / "apps"
    apps_dir.mkdir()
    (apps_dir / "org.garudalinux.firedragon.desktop").write_text(
        "[Desktop Entry]\nType=Application\nName=FireDragon\nGenericName=Web Browser\nExec=firedragon %u\n",
        encoding="utf-8",
    )
    db = Db(tmp_path / "vesper.db")
    await db.open()
    try:
        bus = EventBus()
        state = StateMachine(bus)
        prompts = Prompts(bus, state)
        recents = RecentIndex(
            db,
            roots=[str(tmp_path)],
            deny_paths=[],
            deny_names=[],
            xbel_path=tmp_path / "x.xbel",
        )
        store = EntityStore(
            apps=AppIndex(app_dirs=[apps_dir], desktop_override="KDE"),
            files=FileIndex(db, roots=[str(tmp_path)], deny_paths=[], deny_names=[]),
            music=MusicIndex(
                music_dirs=[],
                video_dirs=[],
                allowed_roots=[str(tmp_path)],
                deny_paths=[],
                deny_names=[],
            ),
            bookmarks=BookmarkIndex(enabled=False),
            recents=recents,
        )
        await store.apps.refresh()

        async def _fake_run(*_a, **_kw):
            return 0, "", ""

        _d, backends = select_backend(
            env_desktop="KDE", runner=_fake_run, has_backlight=False
        )
        reg = Registry()
        register_app_handlers(reg, backends, store)
        disp = Dispatcher(reg, prompts, bus, AuditLog(db), UndoLog(db))

        res = await disp.call(
            "apps.search", {"query": "firedragon"}, Turn(id="t1", session_id="s1")
        )
        assert res.ok
        assert res.data["results"][0]["id"] == "app:org.garudalinux.firedragon"
    finally:
        await db.close()


def test_score_entity_rejects_incidental_single_word_overlap_and_matches_compounds():
    from vesper.index.base import Entity
    from vesper.index.ranking import Single, pick, rank_entities, score_entity

    mpv = Entity(
        id="app:mpv",
        kind="app",
        name="mpv Media Player",
        aliases=("mpv", "media", "media player"),
    )
    fd = Entity(
        id="app:org.garudalinux.firedragon",
        kind="app",
        name="FireDragon",
        aliases=("firedragon", "web browser"),
    )
    # "bottom got media file" must NOT auto-pick mpv as Single (>= 90)
    bad_score = score_entity("bottom got media file", mpv)
    assert bad_score < 70.0
    assert not isinstance(pick(rank_entities("bottom got media file", [mpv])), Single)

    # Compound spoken "fire dragon" cleanly matches FireDragon
    assert score_entity("fire dragon", fd) >= 95.0
    assert isinstance(pick(rank_entities("fire dragon", [fd, mpv])), Single)


async def test_tier1_matches_resolved_rejects_ambiguous_slots():
    from vesper.handlers.ctx import HandlerContext
    from vesper.handlers.registry import Handler, Registry
    from vesper.handlers.result import Result
    from vesper.router.intents import IntentDef, validate_intents
    from vesper.router.slots import Ambiguous, Resolved, default_slot_registry
    from vesper.router.tier1 import Tier1Router

    async def _ok(_ctx: HandlerContext, **_kw) -> Result:
        return Result(ok=True, summary="ok")

    reg = Registry()
    reg.register(Handler(id="app.open", risk="safe", read_only=True, run=_ok))
    sreg = default_slot_registry()

    def _resolve_app(raw: str, _spec):
        if raw == "firefox":
            return Resolved("app:firefox")
        return Ambiguous(
            [{"n": 1, "id": "a", "label": "A"}, {"n": 2, "id": "b", "label": "B"}],
            prompt_text="Which app?",
        )

    sreg.register("app", _resolve_app)
    intents = validate_intents(
        [
            IntentDef(
                id="app.open",
                handler="app.open",
                risk="safe",
                examples=["open [the] {app_id}", "launch {app_id}", "start {app_id}"],
                slots={"app_id": {"type": "app"}},
            )
        ],
        reg,
        sreg,
    )
    bus = EventBus()
    router = Tier1Router(intents, sreg, Prompts(bus, StateMachine(bus)), bus)
    assert await router.matches_resolved("open firefox") is True
    assert await router.matches_resolved("open mystery") is False


async def test_hybrid_stt_suppresses_unk_local_partials():
    from vesper.stt.base import SttResult
    from vesper.stt.hybrid import HybridStt
    from vesper.stt.local import WordConfidence
    from vesper.stt.sarvam import FRAME_SAMPLES
    from vesper.stt.vad import EnergyVad

    class _FakeLocal:
        def start_session(self):
            parts = ["open", "open [unk] file", "[unk]"]

            class _S:
                def accept_pcm(self, _pcm: bytes) -> str:
                    return parts.pop(0) if parts else "[unk]"

                def finalize(self):
                    return "[unk]", [WordConfidence("[unk]", 0.9)]

            return _S()

    class _FakeOpen:
        async def transcribe_pcm(self, _pcm: bytes) -> SttResult:
            return SttResult("open pan pdf", "final", source="offline")

    import numpy as np

    t = np.arange(FRAME_SAMPLES, dtype=np.float32) / 16000.0
    tone = (8000 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.int16).tobytes()
    silence = bytes(FRAME_SAMPLES * 2)

    q: asyncio.Queue[bytes] = asyncio.Queue()
    for f in [tone, tone, tone, silence, silence, silence, silence]:
        q.put_nowait(f)

    seen_partials: list[str] = []
    hybrid = HybridStt(
        Config(),
        vad=EnergyVad(hangover_ms=240.0),
        local=_FakeLocal(),
        cloud=None,
        open_local=_FakeOpen(),
        tier1_matches=lambda _t: False,
    )
    res = await hybrid.transcribe(q, lambda text, **_kw: seen_partials.append(text))
    assert res == SttResult("open pan pdf", "final", source="offline")
    assert seen_partials == ["open"]
    assert all("[unk]" not in p for p in seen_partials)


async def test_tui_streams_tokens_and_prints_prompt_closed_outcome(tmp_path):
    from textual.widgets import RichLog, Static

    from vesper.clients.tui import VesperTui

    app = VesperTui(cfg=Config(state_dir=tmp_path), connect_on_mount=False)
    async with app.run_test():
        stream = app.query_one("#stream", Static)
        log = app.query_one("#log", RichLog)
        assert stream.display is False

        app._show({"type": "token", "seq": 1, "data": {"text": "Hello "}})
        app._show({"type": "token", "seq": 2, "data": {"text": "world!"}})
        assert stream.display is True
        assert app._stream_buf == "Hello world!"

        # Answer clears live stream buffer and hides #stream
        app._show({"type": "answer", "seq": 3, "data": {"text": "Hello world!"}})
        assert stream.display is False
        assert app._stream_buf == ""

        # Mid-stream cancel / IDLE also clears #stream
        app._show({"type": "token", "seq": 4, "data": {"text": "Partial..."}})
        assert stream.display is True
        app._show(
            {"type": "state_changed", "seq": 5, "data": {"state": "IDLE", "reason": ""}}
        )
        assert stream.display is False
        assert app._stream_buf == ""

        # prompt_closed uses `outcome` rather than `reason`
        app._show(
            {
                "type": "prompt_closed",
                "seq": 6,
                "data": {"prompt_id": "p1", "outcome": "confirmed"},
            }
        )
        rendered = "\n".join(line.text for line in log.lines)
        assert "prompt closed (confirmed)" in rendered


async def test_langchain_backend_uses_cfg_max_session_tokens(tmp_path):
    import aiosqlite
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

    from vesper.agent.langchain_backend import LangChainBackend
    from vesper.config import SessionConfig
    from vesper.eval.scripted import ScriptedModel

    cfg = Config(
        state_dir=tmp_path,
        session=SessionConfig(max_session_tokens=48_000),
    )
    conn = await aiosqlite.connect(tmp_path / "ckpt.db")
    try:
        saver = AsyncSqliteSaver(conn)
        await saver.setup()
        backend = LangChainBackend(cfg, [], saver, llm=ScriptedModel(script=["say:hi"]))
        assert backend.max_session_tokens == 48_000
    finally:
        await conn.close()


# ---------------------------------------------------------------------------
# Live-test bug fixes: multi-reminder _pick_job, media.now_playing, +x data files
# ---------------------------------------------------------------------------


async def test_reminder_cancel_multiple_jobs_selects_and_cancels_chosen(tmp_path):
    from datetime import UTC, datetime, timedelta

    from vesper.db import Db
    from vesper.handlers.audit import AuditLog
    from vesper.handlers.ctx import Turn
    from vesper.handlers.dispatcher import Dispatcher
    from vesper.handlers.registry import Registry
    from vesper.handlers.reminders import register_reminder_handlers
    from vesper.handlers.undo import UndoLog
    from vesper.sched.prefs import Prefs
    from vesper.sched.runner import JobRunner
    from vesper.sched.store import JobStore

    db = Db(tmp_path / "vesper.db")
    await db.open()
    try:
        bus = EventBus()
        state = StateMachine(bus)
        state.set(State.THINKING, "t1")

        async def _pick_two(_turn_id: str, *, timeout_s: float | None = None) -> str:
            return "2"

        prompts = Prompts(bus, state, listen_reply=_pick_two)
        t0 = datetime(2026, 12, 15, 9, 0, 0, tzinfo=UTC)
        prefs = Prefs(db, clock=lambda: t0)
        jstore = JobStore(db, clock=lambda: t0)

        async def _noop(_job, _late):
            return None

        jrunner = JobRunner(jstore, bus, notifier=_noop)
        j1, _ = await jstore.create(
            due_at=t0 + timedelta(minutes=10), tz="Asia/Kolkata", text="stretch"
        )
        j2, _ = await jstore.create(
            due_at=t0 + timedelta(minutes=20), tz="Asia/Kolkata", text="call Ravi"
        )

        reg = Registry()
        register_reminder_handlers(reg, prefs, jstore, jrunner)
        disp = Dispatcher(reg, prompts, bus, AuditLog(db), UndoLog(db))

        res = await disp.call("reminder.cancel", {}, Turn(id="t1", session_id="s1"))
        assert res.ok
        assert "call Ravi" in res.summary
        remaining = await jstore.list_active()
        assert [j.id for j in remaining] == [j1.id]
        assert j2.id not in [j.id for j in remaining]
    finally:
        await db.close()


async def test_media_now_playing_formats_playing_paused_and_idle():
    from vesper.backends.kde.media import MprisMedia

    responses = [
        (0, "Playing\tDaft Punk\tInstant Crush\n", ""),
        (0, "Paused\t\tPodcast Episode 4\n", ""),
        (1, "", "No players found"),
    ]

    async def _fake_runner(*_argv: str, **_kw):
        return responses.pop(0)

    media = MprisMedia(runner=_fake_runner, prefer_dbus=False)
    r1 = await media.now_playing()
    assert r1 == {
        "title": "Instant Crush",
        "artist": "Daft Punk",
        "status": "Playing",
        "player": "player",
    }
    r2 = await media.now_playing()
    assert (
        r2 is not None
        and r2["status"] == "Paused"
        and r2["title"] == "Podcast Episode 4"
    )
    r3 = await media.now_playing()
    assert r3 is None


def test_is_executable_or_launcher_allows_ntfs_chmod_docs_blocks_elf_and_shebang(
    tmp_path,
):
    from vesper.handlers.files import _is_executable_or_launcher

    # Plain .txt restored from NTFS/backup with 0755 -> allowed
    plain_txt = tmp_path / "Laptop_Recommendation_list.txt"
    plain_txt.write_text("ThinkPad X1\n", encoding="utf-8")
    plain_txt.chmod(0o755)
    assert _is_executable_or_launcher(plain_txt) is False

    # Plain .pdf with 0755 -> allowed
    plain_pdf = tmp_path / "report.pdf"
    plain_pdf.write_bytes(b"%PDF-1.7\n...")
    plain_pdf.chmod(0o755)
    assert _is_executable_or_launcher(plain_pdf) is False

    # Disguised shebang script with .txt + 0755 -> BLOCKED
    shebang_txt = tmp_path / "sneaky.txt"
    shebang_txt.write_text("#!/bin/sh\nrm -rf /\n", encoding="utf-8")
    shebang_txt.chmod(0o755)
    assert _is_executable_or_launcher(shebang_txt) is True

    # Disguised ELF binary with .txt + 0755 -> BLOCKED
    elf_txt = tmp_path / "binary.txt"
    elf_txt.write_bytes(b"\x7fELF\x02\x01\x01\x00")
    elf_txt.chmod(0o755)
    assert _is_executable_or_launcher(elf_txt) is True

    # .sh always blocked even without +x
    script_sh = tmp_path / "install.sh"
    script_sh.write_text("echo hi\n", encoding="utf-8")
    script_sh.chmod(0o644)
    assert _is_executable_or_launcher(script_sh) is True

    # Extensionless +x file -> BLOCKED
    raw_bin = tmp_path / "mybin"
    raw_bin.write_text("plain bytes", encoding="utf-8")
    raw_bin.chmod(0o755)
    assert _is_executable_or_launcher(raw_bin) is True
