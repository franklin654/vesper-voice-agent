"""Phase 2 Step 13 fault-injection suite covering all 14 rows of Guide §13.2.

Each fault test asserts:
1. Graceful error or clear summary (never an uncaught daemon crash).
2. Clean return to the expected rest state (`IDLE` or `COMMAND_SESSION`).
3. A working next turn / operation afterwards.
"""

from __future__ import annotations

import asyncio
import contextlib
import errno
import logging
import os
import sys
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from typing import Any

import aiosqlite
import httpx
from fastapi.testclient import TestClient
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatResult
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from vesper.agent.adapters import tools_for_profile
from vesper.agent.langchain_backend import LangChainBackend
from vesper.api import build_app
from vesper.audio.hub import FrameHub
from vesper.backends.select import select_backend
from vesper.bus import EventBus
from vesper.config import Config, Features, FilesConfig, SchedulerConfig, SessionConfig
from vesper.db import Db
from vesper.files.workingset import WorkingSet
from vesper.handlers.audit import AuditLog
from vesper.handlers.ctx import HandlerContext, Turn
from vesper.handlers.dispatcher import Dispatcher
from vesper.handlers.files import cleanup_partial_files, register_file_handlers
from vesper.handlers.proc import run_cmd
from vesper.handlers.registry import Handler, Registry
from vesper.handlers.result import Inverse, Result
from vesper.handlers.session import register_session_handlers
from vesper.handlers.system import (
    register_calc_handlers,
    register_system_handlers,
    register_time_handlers,
)
from vesper.handlers.undo import UndoLog
from vesper.index.apps import AppIndex
from vesper.index.bookmarks import BookmarkIndex
from vesper.index.files import FileIndex
from vesper.index.music import MusicIndex
from vesper.index.recents import RecentIndex
from vesper.index.refresher import IndexRefresher
from vesper.index.store import EntityStore
from vesper.prompts import Prompts
from vesper.protocol import Event, EventType, State
from vesper.router.composite import CompositeBackend
from vesper.router.intents import (
    COMMAND_SESSION_INTENT_FILES,
    FILE_INTENT_FILES,
    SCHEDULER_INTENT_FILES,
    WINDOW_INTENT_FILES,
    load_intents,
)
from vesper.router.slots import default_slot_registry
from vesper.router.tier1 import Tier1Router
from vesper.sched.runner import JobRunner
from vesper.sched.store import JobStore
from vesper.session import Session
from vesper.session_ids import SessionIds
from vesper.state import StateMachine
from vesper.stt.base import SttResult
from vesper.stt.breaker import CircuitBreaker
from vesper.stt.sarvam import FRAME_SAMPLES, SarvamStt
from vesper.supervisor import Supervisor


async def _open_db(path) -> Db:
    db = Db(path)
    await db.open()
    return db


async def _make_dispatcher(
    tmp_path,
    *,
    confirm_s: float = 0.2,
    select_s: float = 0.2,
    ask_s: float = 0.2,
):
    db = await _open_db(tmp_path / "vesper.db")
    bus = EventBus()
    state = StateMachine(bus)
    prompts = Prompts(bus, state)
    registry = Registry()
    audit = AuditLog(db)
    undo = UndoLog(db)
    dispatcher = Dispatcher(
        registry,
        prompts,
        bus,
        audit,
        undo,
        confirm_s=confirm_s,
        select_s=select_s,
        ask_s=ask_s,
    )
    return db, bus, state, prompts, registry, audit, undo, dispatcher


# ---------------------------------------------------------------------------
# Row 1: A handler raises -> error result; dispatcher survives; next turn works
# ---------------------------------------------------------------------------
async def test_fault_01_handler_raises_dispatcher_survives(tmp_path):
    db, _bus, state, _prompts, reg, _audit, _undo, disp = await _make_dispatcher(
        tmp_path
    )
    try:

        async def _boom(_ctx: HandlerContext) -> Result:
            raise RuntimeError("synthetic handler crash")

        async def _ok(_ctx: HandlerContext) -> Result:
            return Result(ok=True, summary="still alive")

        reg.register(Handler(id="test.boom", risk="safe", read_only=True, run=_boom))
        reg.register(Handler(id="test.ok", risk="safe", read_only=True, run=_ok))

        r1 = await disp.call("test.boom", {}, Turn(id="t1", session_id="s1"))
        assert not r1.ok
        assert "didn't work" in r1.summary.lower()
        assert state.get() == State.IDLE.value

        r2 = await disp.call("test.ok", {}, Turn(id="t2", session_id="s1"))
        assert r2.ok
        assert r2.summary == "still alive"
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# Row 2: A handler hangs -> "that took too long"; child subprocess killed & reaped
# ---------------------------------------------------------------------------
async def test_fault_02_handler_hangs_kills_subprocess_no_zombie(tmp_path):
    db, _bus, state, _prompts, reg, _audit, _undo, disp = await _make_dispatcher(
        tmp_path
    )
    pid_file = tmp_path / "child.pid"
    try:

        async def _hang(_ctx: HandlerContext) -> Result:
            script = (
                f"import os, time; open({str(pid_file)!r}, 'w').write(str(os.getpid())); "
                "time.sleep(60)"
            )
            await run_cmd(sys.executable, "-c", script, timeout=10.0)
            return Result(ok=True, summary="unreachable")

        async def _ok(_ctx: HandlerContext) -> Result:
            return Result(ok=True, summary="next ok")

        reg.register(
            Handler(
                id="test.hang",
                risk="safe",
                read_only=True,
                timeout_s=0.35,
                run=_hang,
            )
        )
        reg.register(Handler(id="test.ok", risk="safe", read_only=True, run=_ok))

        r1 = await disp.call("test.hang", {}, Turn(id="t1", session_id="s1"))
        assert not r1.ok
        assert r1.summary == "that took too long"
        assert state.get() == State.IDLE.value

        # Allow kernel a moment to finish reaping if needed, then verify child is gone
        if pid_file.exists():
            child_pid = int(pid_file.read_text().strip())
            await asyncio.sleep(0.05)
            # Either ProcessLookupError (fully reaped) or never a zombie
            alive = True
            try:
                os.kill(child_pid, 0)
            except OSError as exc:
                if exc.errno == errno.ESRCH:
                    alive = False
            assert not alive, f"child process {child_pid} survived handler timeout"

        r2 = await disp.call("test.ok", {}, Turn(id="t2", session_id="s1"))
        assert r2.ok and r2.summary == "next ok"
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# Row 3: Missing program in PATH -> capability_missing logged; friendly error
# ---------------------------------------------------------------------------
async def test_fault_03_missing_program_logs_capability_missing(
    tmp_path, monkeypatch, caplog
):
    db, _bus, state, _prompts, reg, _audit, _undo, disp = await _make_dispatcher(
        tmp_path
    )
    try:
        # Remove wpctl / spectacle from PATH via shutil.which monkeypatch
        monkeypatch.setattr("vesper.backends.kde.shutil.which", lambda _cmd: None)
        _desk, backends = select_backend(env_desktop="KDE", has_backlight=False)
        assert backends.audio is None
        assert backends.screenshot is None

        cfg = Config(state_dir=tmp_path, data_dir=tmp_path)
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
        register_time_handlers(reg)
        register_system_handlers(reg, backends, store, cfg)

        with caplog.at_level(logging.WARNING, logger="vesper.handlers.registry"):
            missing = reg.apply_backend(backends)

        assert "volume.up" in missing
        assert "screenshot.take" in missing
        assert any("capability_missing" in rec.getMessage() for rec in caplog.records)

        r_miss = await disp.call("volume.up", {}, Turn(id="t1", session_id="s1"))
        assert not r_miss.ok
        assert (
            "not supported" in r_miss.summary.lower()
            or "isn't supported" in r_miss.summary.lower()
        )
        assert state.get() == State.IDLE.value

        # Next unaffected handler still succeeds
        r_ok = await disp.call("time.now", {}, Turn(id="t2", session_id="s1"))
        assert r_ok.ok
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# Row 4: Prompt never answered -> denied/cancelled on timeout; rest state; next ok
# ---------------------------------------------------------------------------
async def test_fault_04_unanswered_prompt_times_out_to_rest_state(tmp_path):
    db, bus, state, prompts, reg, _audit, _undo, disp = await _make_dispatcher(
        tmp_path, confirm_s=0.12
    )
    ran = {"dangerous": 0}
    try:

        async def _danger(_ctx: HandlerContext) -> Result:
            ran["dangerous"] += 1
            return Result(ok=True, summary="boom")

        async def _safe(_ctx: HandlerContext) -> Result:
            return Result(ok=True, summary="safe ok")

        reg.register(
            Handler(
                id="test.danger",
                risk="destructive",
                read_only=False,
                describe=lambda _a: "Delete everything?",
                run=_danger,
            )
        )
        reg.register(Handler(id="test.safe", risk="safe", read_only=True, run=_safe))

        state.set(State.THINKING, "t1", reason="test")
        r1 = await disp.call("test.danger", {}, Turn(id="t1", session_id="s1"))
        assert not r1.ok
        assert "not confirmed" in r1.summary.lower()
        assert ran["dangerous"] == 0
        assert prompts.active is None
        assert any(
            ev.type is EventType.PROMPT_CLOSED and ev.data.get("outcome") == "timeout"
            for ev in bus._history
        )
        # Supervisor returns to rest state once turn completes
        state.set(State.IDLE, "t1", reason="turn_end")
        assert state.get() == State.IDLE.value

        r2 = await disp.call("test.safe", {}, Turn(id="t2", session_id="s1"))
        assert r2.ok and r2.summary == "safe ok"
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# Row 5: Stale prompt id -> confirm for a closed prompt is ignored
# ---------------------------------------------------------------------------
async def test_fault_05_stale_prompt_id_ignored(tmp_path):
    db, _bus, state, prompts, reg, _audit, _undo, disp = await _make_dispatcher(
        tmp_path, confirm_s=1.0
    )
    try:
        # Open and close one prompt to capture a real closed prompt id
        state.set(State.THINKING, "t1", reason="test")
        waiter = asyncio.create_task(
            prompts.open("confirm", "t1", "Confirm?", expires_s=1.0)
        )
        await asyncio.sleep(0.02)
        assert prompts.active is not None
        old_id = prompts.active.id
        assert prompts.resolve(old_id, False) is True
        assert await waiter is False
        state.set(State.IDLE, "t1")

        # Sending a stale confirmation for the already-closed prompt is ignored
        assert prompts.resolve(old_id, True) is False
        assert state.get() == State.IDLE.value

        # Even while a new prompt is open, the stale id is still ignored
        state.set(State.THINKING, "t2", reason="test")
        waiter2 = asyncio.create_task(
            prompts.open("confirm", "t2", "Confirm 2?", expires_s=1.0)
        )
        await asyncio.sleep(0.02)
        assert prompts.active is not None
        new_id = prompts.active.id
        assert new_id != old_id
        assert prompts.resolve(old_id, True) is False
        assert prompts.active is not None and prompts.active.id == new_id
        assert prompts.resolve(new_id, True) is True
        assert await waiter2 is True
        state.set(State.IDLE, "t2")
        assert state.get() == State.IDLE.value

        async def _ok(_ctx: HandlerContext) -> Result:
            return Result(ok=True, summary="ok")

        reg.register(Handler(id="test.ok", risk="safe", read_only=True, run=_ok))
        assert (await disp.call("test.ok", {}, Turn(id="t3", session_id="s1"))).ok
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# Row 6: Index refresh crashes -> daemon carries on, old data served, health degraded
# ---------------------------------------------------------------------------
async def test_fault_06_index_refresh_crash_serves_old_data_and_degraded_health(
    tmp_path, monkeypatch
):
    db = await _open_db(tmp_path / "vesper.db")
    bus = EventBus()
    docs = tmp_path / "Documents"
    docs.mkdir()
    (docs / "quarterly-plan.txt").write_text("Q4 goals", encoding="utf-8")
    try:
        recents = RecentIndex(
            db,
            roots=[str(docs)],
            deny_paths=[],
            deny_names=[],
            xbel_path=tmp_path / "x.xbel",
        )
        store = EntityStore(
            apps=AppIndex(app_dirs=[], desktop_override="KDE"),
            files=FileIndex(db, roots=[str(docs)], deny_paths=[], deny_names=[]),
            music=MusicIndex(
                music_dirs=[],
                video_dirs=[],
                allowed_roots=[str(docs)],
                deny_paths=[],
                deny_names=[],
            ),
            bookmarks=BookmarkIndex(enabled=False),
            recents=recents,
        )
        await store.refresh_all(full=True)
        before = await store.search("file", "quarterly plan")
        assert len(before) == 1

        orig_refresh = store.files.refresh

        async def _crash_refresh(*_a, **_kw):
            raise OSError("simulated disk error during file scan")

        monkeypatch.setattr(store.files, "refresh", _crash_refresh)
        refresher = IndexRefresher(store, bus, startup_delay_s=0.0)
        ok = await refresher.refresh_once(include_apps=True, full=False)
        assert ok is False

        # Health event emitted as degraded for component="index"
        assert any(
            ev.type is EventType.HEALTH
            and ev.data.get("component") == "index"
            and ev.data.get("status") == "degraded"
            and ev.data.get("index") == "files"
            for ev in bus._history
        )
        # Old indexed data is STILL served
        after = await store.search("file", "quarterly plan")
        assert len(after) == 1
        assert after[0].entity.name == "quarterly-plan.txt"

        # Recovery on next refresh
        monkeypatch.setattr(store.files, "refresh", orig_refresh)
        assert await refresher.refresh_once(include_apps=False, full=False) is True
        assert any(
            ev.type is EventType.HEALTH
            and ev.data.get("component") == "index"
            and ev.data.get("status") == "ok"
            for ev in bus._history
        )
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# Row 7: Audit write fails -> action completes + health degraded;
#        Undo push fails -> summary says "done, but it can't be undone" + health degraded
# ---------------------------------------------------------------------------
async def test_fault_07_audit_and_undo_db_failures_degrade_gracefully(
    tmp_path, monkeypatch
):
    db, bus, state, _prompts, reg, audit, undo, disp = await _make_dispatcher(tmp_path)
    try:

        async def _rev(_ctx: HandlerContext) -> Result:
            return Result(
                ok=True,
                summary="Copied report.txt.",
                inverse=Inverse("test.inv", {"k": "v"}),
            )

        reg.register(
            Handler(id="test.rev", risk="reversible", read_only=False, run=_rev)
        )

        # (a) Audit write fails (e.g. locked SQLite DB)
        orig_audit_write = audit.write

        async def _locked_audit(*_a, **_kw):
            raise aiosqlite.OperationalError("database is locked")

        monkeypatch.setattr(audit, "write", _locked_audit)
        r_audit = await disp.call("test.rev", {}, Turn(id="t1", session_id="s1"))
        assert r_audit.ok
        assert r_audit.summary == "Copied report.txt."
        assert any(
            ev.type is EventType.HEALTH
            and ev.data.get("component") == "db"
            and ev.data.get("status") == "degraded"
            for ev in bus._history
        )
        monkeypatch.setattr(audit, "write", orig_audit_write)

        # (b) Undo push fails -> action still completes with explicit warning suffix
        bus._history.clear()
        orig_undo_push = undo.push

        async def _locked_undo(*_a, **_kw):
            raise aiosqlite.OperationalError("database is locked")

        monkeypatch.setattr(undo, "push", _locked_undo)
        r_undo = await disp.call("test.rev", {}, Turn(id="t2", session_id="s1"))
        assert r_undo.ok
        assert "done, but it can't be undone" in r_undo.summary
        assert any(
            ev.type is EventType.HEALTH
            and ev.data.get("component") == "db"
            and ev.data.get("status") == "degraded"
            for ev in bus._history
        )
        monkeypatch.setattr(undo, "push", orig_undo_push)

        # (c) Next turn works normally once DB recovers
        r_ok = await disp.call("test.rev", {}, Turn(id="t3", session_id="s1"))
        assert r_ok.ok and r_ok.summary == "Copied report.txt."
        assert state.get() == State.IDLE.value
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# Row 8: Daemon killed mid-copy -> next start removes .vesper-partial-*; no half file
# ---------------------------------------------------------------------------
async def test_fault_08_crash_mid_copy_cleans_partial_files_on_startup(tmp_path):
    db, _bus, state, _prompts, reg, _audit, _undo, disp = await _make_dispatcher(
        tmp_path
    )
    docs = tmp_path / "Documents"
    reports = docs / "Reports"
    reports.mkdir(parents=True)
    src = docs / "budget.xlsx"
    src.write_text("full-budget-data", encoding="utf-8")
    # Simulate kill -9 mid-copy: leftover partial temp file, no destination half-file
    leftover = reports / ".vesper-partial-deadbeef1234.tmp"
    leftover.write_bytes(b"half-written-bytes")
    assert not (reports / "budget.xlsx").exists()

    try:
        removed = cleanup_partial_files([docs])
        assert removed == 1
        assert not leftover.exists()
        assert not (reports / "budget.xlsx").exists()

        # Subsequent copy succeeds cleanly
        cfg = Config(
            state_dir=tmp_path,
            data_dir=tmp_path,
            files=FilesConfig(allowed_roots=[str(docs)], deny_paths=[]),
        )
        recents = RecentIndex(
            db,
            roots=[str(docs)],
            deny_paths=[],
            deny_names=[],
            xbel_path=tmp_path / "x.xbel",
        )
        store = EntityStore(
            apps=AppIndex(app_dirs=[], desktop_override="KDE"),
            files=FileIndex(db, roots=[str(docs)], deny_paths=[], deny_names=[]),
            music=MusicIndex(
                music_dirs=[],
                video_dirs=[],
                allowed_roots=[str(docs)],
                deny_paths=[],
                deny_names=[],
            ),
            bookmarks=BookmarkIndex(enabled=False),
            recents=recents,
        )
        await store.refresh_all(full=True)
        _desk, backends = select_backend(env_desktop="KDE", has_backlight=False)
        register_file_handlers(
            reg, store, WorkingSet(), cfg, backends, trash_dir=tmp_path / "Trash"
        )
        file_hits = await store.search("file", "budget")
        dir_hits = await store.resolve_folder_candidates("Reports", roots=[str(docs)])
        res = await disp.call(
            "files.copy",
            {"file_id": file_hits[0].entity.id, "folder_id": dir_hits[0].id},
            Turn(id="t1", session_id="s1"),
        )
        assert res.ok
        assert (reports / "budget.xlsx").read_text(
            encoding="utf-8"
        ) == "full-budget-data"
        assert state.get() == State.IDLE.value
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# Row 9: Daemon killed during reminder delivery -> re-delivered once at start
# ---------------------------------------------------------------------------
async def test_fault_09_crash_mid_reminder_delivery_redelivers_once(tmp_path):
    db_path = tmp_path / "vesper.db"
    t0 = datetime(2026, 12, 5, 9, 0, 0, tzinfo=UTC)

    # First daemon process: creates & claims job (status='in_flight'), then "crashes"
    db1 = await _open_db(db_path)
    try:
        store1 = JobStore(db1, clock=lambda: t0)
        job, created = await store1.create(
            due_at=t0 - timedelta(seconds=10),
            tz="Asia/Kolkata",
            text="take medicine",
            kind="reminder",
            turn_id="t1",
        )
        assert created is True
        assert await store1.claim_one(job.id, now_utc=t0) is True
        mid = await store1.get(job.id)
        assert mid is not None and mid.status == "in_flight"
    finally:
        await db1.close()

    # Restarted daemon process: reconciles once at startup
    db2 = await _open_db(db_path)
    try:
        bus = EventBus()
        delivered: list[str] = []

        async def _notify(j, _late):
            delivered.append(j.id)

        store2 = JobStore(db2, clock=lambda: t0 + timedelta(seconds=5))
        runner = JobRunner(
            store2, bus, SchedulerConfig(grace_s=3600.0), notifier=_notify
        )
        count1 = await runner.reconcile()
        assert count1 == 1
        assert delivered == [job.id]

        after = await store2.get(job.id)
        assert after is not None and after.status == "awaiting_ack"
        assert any(
            ev.type is EventType.REMINDER_FIRED and ev.data.get("job_id") == job.id
            for ev in bus._history
        )

        # Second reconcile right after does NOT duplicate delivery
        count2 = await runner.reconcile()
        assert count2 == 0
        assert delivered == [job.id]

        # Subsequent ack works cleanly
        assert await store2.ack(job.id) is True
    finally:
        await db2.close()


# ---------------------------------------------------------------------------
# Row 10: Sarvam connection drops mid-utterance -> one reconnect and replay
# ---------------------------------------------------------------------------
class _FakeEv:
    def __init__(self, event: str, text: str = "") -> None:
        self.event = event
        self.text = text


class _FakeWs:
    def __init__(
        self,
        *,
        final_text: str | None = None,
        drop_after_chunks: int | None = None,
    ) -> None:
        self.final_text = final_text
        self.drop_after_chunks = drop_after_chunks
        self.sent_audio: list[str] = []
        self.closed = False
        self._ready = asyncio.Event()

    async def send_realtime_audio_input(self, msg: Any) -> None:
        self.sent_audio.append(msg.audio)
        if (
            self.drop_after_chunks is not None
            and len(self.sent_audio) >= self.drop_after_chunks
        ):
            raise ConnectionResetError("simulated mid-utterance drop")
        if len(self.sent_audio) >= 2:
            self._ready.set()

    async def send_realtime_ping(self, _msg: Any) -> None:
        return None

    async def send_realtime_end(self, _end: Any) -> None:
        self._ready.set()

    def __aiter__(self):
        return self._iter()

    async def _iter(self):
        await self._ready.wait()
        if self.final_text is not None:
            yield _FakeEv("vad.speech_start")
            yield _FakeEv("transcript.partial", self.final_text[:8])
            yield _FakeEv("vad.speech_end")
            yield _FakeEv("transcript.final", self.final_text)


class _FakeCm:
    def __init__(self, ws: _FakeWs) -> None:
        self.ws = ws

    async def __aenter__(self) -> _FakeWs:
        return self.ws

    async def __aexit__(self, *_a: object) -> None:
        self.ws.closed = True


class _FakeSarvamClient:
    def __init__(self, sockets: list[_FakeWs]) -> None:
        self._sockets = list(sockets)
        self.opened: list[_FakeWs] = []
        self.speech_to_text_realtime_streaming = self

    def connect(self, **_kw: Any) -> _FakeCm:
        ws = self._sockets.pop(0)
        self.opened.append(ws)
        return _FakeCm(ws)


async def test_fault_10_sarvam_drop_mid_utterance_reconnects_and_replays():
    ws1 = _FakeWs(drop_after_chunks=2)
    ws2 = _FakeWs(final_text="recovered transcript")
    ws3 = _FakeWs(final_text="next utterance ok")
    client = _FakeSarvamClient([ws1, ws2, ws3])
    cloud = SarvamStt(
        Config(), breaker=CircuitBreaker(failures=3, cool_off_s=60), client=client
    )

    frame = bytes(FRAME_SAMPLES * 2)
    buf = [frame, frame, frame]

    r1 = await cloud.replay_and_finish(buf, None, lambda *_a, **_kw: None)
    assert r1 == SttResult("recovered transcript", "final", source="cloud")
    assert len(client.opened) == 2
    assert len(ws2.sent_audio) >= len(buf)

    # Next utterance works cleanly
    r2 = await cloud.replay_and_finish(buf, None, lambda *_a, **_kw: None)
    assert r2 == SttResult("next utterance ok", "final", source="cloud")
    assert len(client.opened) == 3


# ---------------------------------------------------------------------------
# Row 11: llama-server is dead -> router turns STILL WORK; agent turn -> error + IDLE
# ---------------------------------------------------------------------------
class _DeadLocalModel(BaseChatModel):
    """Simulates a dead llama-server refusing every HTTP connection."""

    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "dead-local"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(
        self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs
    ) -> ChatResult:
        self.calls += 1
        raise httpx.ConnectError("Connection refused (llama-server dead)")

    async def _agenerate(
        self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs
    ) -> ChatResult:
        self.calls += 1
        raise httpx.ConnectError("Connection refused (llama-server dead)")


async def test_fault_11_llama_server_dead_router_works_agent_errors(tmp_path):
    cfg = Config(
        state_dir=tmp_path / "state",
        data_dir=tmp_path / "data",
        features=Features(
            router=True,
            semantic_router=False,
            system_handlers=True,
            windows=False,
            files=False,
            scheduler=False,
            command_session=False,
        ),
    )
    cfg.state_dir.mkdir(parents=True, exist_ok=True)
    db = await _open_db(tmp_path / "vesper.db")
    conn = await aiosqlite.connect(tmp_path / "ckpt.db")
    try:
        saver = AsyncSqliteSaver(conn)
        await saver.setup()
        bus = EventBus()
        state = StateMachine(bus)
        prompts = Prompts(bus, state)
        sessions = SessionIds(idle_s=600)

        paused = {"count": 0}

        async def _fake_runner(*argv: str, **_kw: Any) -> tuple[int, str, str]:
            if argv and argv[0] == "playerctl":
                paused["count"] += 1
                return 0, "", ""
            return 0, "", ""

        _desk, backends = select_backend(
            env_desktop="KDE", runner=_fake_runner, has_backlight=False
        )

        # Override media backend with a deterministic fake pause
        class _FakeMedia:
            async def pause(self) -> None:
                paused["count"] += 1

            async def play(self) -> None:
                return None

            async def play_pause(self) -> None:
                paused["count"] += 1

            async def next_track(self) -> None:
                return None

            async def prev_track(self) -> None:
                return None

            async def now_playing(self) -> str | None:
                return None

        backends.media = _FakeMedia()  # type: ignore[assignment]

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

        reg = Registry()
        disp = Dispatcher(reg, prompts, bus, AuditLog(db), UndoLog(db))
        register_time_handlers(reg)
        register_calc_handlers(reg)
        register_session_handlers(reg, sessions)
        register_system_handlers(reg, backends, store, cfg)
        reg.apply_backend(backends)

        slot_registry = default_slot_registry()
        store.register_slot_resolvers(slot_registry, cfg=cfg)
        intents = load_intents(
            None,
            reg,
            slot_registry,
            skip_files=(
                WINDOW_INTENT_FILES
                | FILE_INTENT_FILES
                | SCHEDULER_INTENT_FILES
                | COMMAND_SESSION_INTENT_FILES
            ),
        )
        router = Tier1Router(intents, slot_registry, prompts, bus)
        dead_llm = _DeadLocalModel()
        agent = LangChainBackend(
            cfg,
            tools_for_profile(reg, disp, "core"),
            saver,
            llm=dead_llm,
            sessions=sessions,
        )
        backend = CompositeBackend(router, disp, agent, prompts, bus, cfg.features)
        sup = Supervisor(cfg, bus, state, backend, sessions=sessions)

        # 1. Router turn "what time is it" succeeds with 0 LLM calls
        assert sup.start_text_turn("what time is it", source="eval")
        await sup.wait_current_turn()
        assert state.get() == State.IDLE.value
        assert dead_llm.calls == 0
        assert any(ev.type is EventType.ANSWER for ev in bus._history)

        # 2. Router turn "pause" succeeds with 0 LLM calls
        bus._history.clear()
        assert sup.start_text_turn("pause", source="eval")
        await sup.wait_current_turn()
        assert state.get() == State.IDLE.value
        assert dead_llm.calls == 0
        assert paused["count"] == 1

        # 3. Agent turn hits dead llama-server -> emits recoverable error + returns to IDLE
        bus._history.clear()
        assert sup.start_text_turn("explain how Linux namespaces work", source="eval")
        await sup.wait_current_turn()
        assert state.get() == State.IDLE.value
        assert dead_llm.calls >= 1
        assert any(
            ev.type is EventType.ERROR and ev.data.get("code") == "model_unavailable"
            for ev in bus._history
        )

        # 4. Next router turn still works cleanly after agent error
        bus._history.clear()
        assert sup.start_text_turn("what time is it", source="eval")
        await sup.wait_current_turn()
        assert state.get() == State.IDLE.value
        assert any(ev.type is EventType.ANSWER for ev in bus._history)
    finally:
        await db.close()
        with contextlib.suppress(Exception):
            await conn.close()


# ---------------------------------------------------------------------------
# Row 12: Wake word during a prompt -> ignored (state is AWAITING_REPLY, not IDLE)
# ---------------------------------------------------------------------------
async def test_fault_12_wake_word_during_prompt_ignored(tmp_path):
    cfg = Config(state_dir=tmp_path / "state", data_dir=tmp_path / "data")
    cfg.state_dir.mkdir(parents=True, exist_ok=True)
    bus = EventBus()
    state = StateMachine(bus)
    prompts = Prompts(bus, state)
    hub = FrameHub()
    hub.subscribe("wake")

    stt_calls = {"n": 0}

    class _NeverStt:
        async def transcribe(self, *_a, **_kw) -> SttResult:
            stt_calls["n"] += 1
            return SttResult("should not run", "final", source="local")

    class _Cue:
        async def play(self) -> None:
            return None

    class _NoopBackend:
        async def run(self, *_a, **_kw) -> AsyncIterator[Event]:
            yield Event(type=EventType.ANSWER, data={"text": "ok"})

    sup = Supervisor(cfg, bus, state, _NoopBackend())
    sess = Session(cfg, bus, state, hub, None, _NeverStt(), sup, _Cue())

    # Open a prompt -> state transitions to AWAITING_REPLY
    state.set(State.THINKING, "t1", reason="test")
    prompt_task = asyncio.create_task(
        prompts.open("confirm", "t1", "Close Firefox?", expires_s=2.0)
    )
    await asyncio.sleep(0.02)
    assert state.get() == State.AWAITING_REPLY.value

    # Fire wake word while prompt is open -> must be ignored
    sess.on_wake(0.95)
    await asyncio.sleep(0.02)
    assert state.get() == State.AWAITING_REPLY.value
    assert stt_calls["n"] == 0
    assert not any(ev.type is EventType.WAKE for ev in bus._history)

    # Answering the prompt still succeeds cleanly and returns to rest state
    assert prompts.active is not None
    assert prompts.resolve(prompts.active.id, False) is True
    assert await prompt_task is False
    state.set(State.IDLE, "t1")
    assert state.get() == State.IDLE.value


# ---------------------------------------------------------------------------
# Row 13: Popup crashes (abrupt WS close) -> daemon carries on; reconnect resyncs
# ---------------------------------------------------------------------------
def test_fault_13_popup_crash_daemon_continues_and_reconnect_resyncs(tmp_path):
    cfg = Config(state_dir=tmp_path)
    bus = EventBus()
    state = StateMachine(bus)

    class _SimpleBackend:
        async def run(self, *_a, **_kw) -> AsyncIterator[Event]:
            yield Event(type=EventType.ANSWER, data={"text": "ok"})

    sup = Supervisor(cfg, bus, state, _SimpleBackend())
    client = TestClient(build_app(cfg, bus, state, sup, "tok", lambda _c: None))

    # Popup 1 connects, gets snapshot + one live event, then "crashes" (disconnects)
    with client.websocket_connect("/ws?token=tok") as ws1:
        snap = ws1.receive_json()
        assert snap["type"] == "state_changed" and snap["data"]["snapshot"] is True
        bus.emit(
            Event(type=EventType.ANSWER, turn_id="t1", data={"text": "before crash"})
        )
        ev1 = ws1.receive_json()
        assert ev1["data"]["text"] == "before crash"
        last_seq = ev1["seq"]

    # While no popup is connected, daemon keeps running and emitting events
    assert client.get("/health").json()["ok"] is True
    bus.emit(Event(type=EventType.ANSWER, turn_id="t2", data={"text": "missed 1"}))
    bus.emit(Event(type=EventType.ANSWER, turn_id="t3", data={"text": "missed 2"}))

    # Popup 2 reconnects with ?since=<last_seq> and resyncs missed events in order
    with client.websocket_connect(f"/ws?token=tok&since={last_seq}") as ws2:
        snap2 = ws2.receive_json()
        assert snap2["type"] == "state_changed" and snap2["data"]["snapshot"] is True
        m1 = ws2.receive_json()
        m2 = ws2.receive_json()
        assert m1["data"]["text"] == "missed 1"
        assert m2["data"]["text"] == "missed 2"
        assert m2["seq"] > m1["seq"] > last_seq


# ---------------------------------------------------------------------------
# Row 14: Command session fault -> error emitted, returns to COMMAND_SESSION, next works
# ---------------------------------------------------------------------------
async def test_fault_14_command_session_fault_returns_to_rest_state(tmp_path):
    cfg = Config(
        state_dir=tmp_path / "state",
        data_dir=tmp_path / "data",
        features=Features(command_session=True, conversation=False),
        session=SessionConfig(command_idle_s=0.15, command_max_s=10.0),
    )
    cfg.state_dir.mkdir(parents=True, exist_ok=True)
    bus = EventBus()
    state = StateMachine(bus)
    hub = FrameHub()
    hub.subscribe("wake")

    class _Cue:
        async def play(self) -> None:
            return None

    script = [
        SttResult("fault me", "final", source="local"),
        SttResult("volume up", "final", source="local"),
        SttResult("that's all", "final", source="local"),
    ]

    class _Stt:
        async def transcribe(self, *_a, **_kw) -> SttResult:
            await asyncio.sleep(0.01)
            return (
                script.pop(0)
                if script
                else SttResult(None, "no_speech", source="local")
            )

    seen: list[str] = []

    class _FaultOnceBackend:
        async def run(self, _tid: str, text: str, **_kw) -> AsyncIterator[Event]:
            seen.append(text)
            if text == "fault me":
                raise RuntimeError("boom inside command session turn")
            yield Event(type=EventType.ANSWER, data={"text": f"ok: {text}"})

    sup = Supervisor(cfg, bus, state, _FaultOnceBackend())
    sess = Session(cfg, bus, state, hub, None, _Stt(), sup, _Cue(), tick_cue=_Cue())
    sup._rest_state_fn = sess.rest_state
    sup._on_turn_done = sess.on_turn_done

    assert sess.start_command_session() is True
    assert sess._cmd_task is not None
    await asyncio.wait_for(sess._cmd_task, timeout=2.0)

    # Error emitted on first turn, returned to COMMAND_SESSION rest state, second turn ran
    assert any(ev.type is EventType.ERROR for ev in bus._history)
    state_seq = [ev.data["state"] for ev in bus._history if ev.type is EventType.STATE]
    assert State.COMMAND_SESSION.value in state_seq
    assert seen == ["fault me", "volume up"]
    assert state.get() == State.IDLE.value
