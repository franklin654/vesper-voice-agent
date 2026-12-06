"""LangChain eval backend (`--backend langchain`) for mechanics and live agent suites.

Layer:
    Eval / Agent Backend. Executes `Case` scripts through the real
    `LangChainBackend`, `AsyncSqliteSaver`, `Dispatcher`, and `Registry`
    (using `ScriptedModel` when `context.model_script` is set, or the
    configured `llama-server` otherwise).

Boundaries:
    - Eval harness only; isolates each case in a temporary SQLite directory
      and always closes `aiosqlite` connections in `finally`.

Feature flags:
    - None; registers time, calc, placeholders, session, and reminder handlers.

Concurrency:
    - Async per-case execution on the caller's `asyncio` event loop with a
      virtual clock for `wait_s` / `advance_s` script steps.

Invariants:
    - Caps repeated timeout resumes at `MAX_TIMEOUT_RESUMES = 3` so parked
      threads are detected cleanly without infinite loops.

Failure modes:
    - Propagates exceptions to `runner.py`, which records `status="error"`.

Side effects:
    - Writes temporary SQLite checkpoints and `vesper.db` inside a
      `TemporaryDirectory` cleaned up on exit.

References:
    - Phase 1 Step 7 Guide v1.2, `make eval-mechanics`, `make eval-agent`.
"""

import contextlib
import tempfile
import uuid
from datetime import datetime
from pathlib import Path

import aiosqlite
from langchain_core.messages import AIMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from ..agent.adapters import tools_for_profile
from ..agent.langchain_backend import LangChainBackend
from ..bus import EventBus
from ..config import load_config
from ..db import Db
from ..handlers.audit import AuditLog
from ..handlers.ctx import Turn
from ..handlers.dispatcher import Dispatcher
from ..handlers.placeholders import register_placeholders
from ..handlers.registry import Registry
from ..handlers.reminders import register_reminder_handlers
from ..handlers.session import register_session_handlers
from ..handlers.system.calc import register_calc_handlers
from ..handlers.system.time import register_time_handlers
from ..handlers.undo import UndoLog
from ..prompts import Prompts
from ..protocol import EventType as T
from ..protocol import State
from ..sched.prefs import Prefs
from ..sched.runner import JobRunner
from ..sched.store import JobStore
from ..session_ids import SessionIds
from ..state import StateMachine
from .schema import Case, TurnResult
from .scripted import ScriptedModel

MAX_TIMEOUT_RESUMES = (
    3  # after this many unanswered questions the thread counts as parked
)


async def collect(stream):
    """Drain an async `Event` iterator into a list."""
    return [ev async for ev in stream]


class AgentEvalBackend:
    """Eval `Backend` running each `Case` in an isolated temporary `LangChainBackend`."""

    def __init__(self, cfg=None):
        """Initialise the backend with optional `Config` (defaults to `load_config()`)."""
        self.cfg = cfg or load_config()

    async def run_case(self, case: Case) -> TurnResult:
        """Run `case` in a fresh temporary directory and close all DB handles afterwards."""
        with tempfile.TemporaryDirectory() as tmp:
            run = _CaseRun(self.cfg, case, Path(tmp))
            try:
                return await run.play()
            finally:
                await run.close()


class _CaseRun:
    def __init__(self, cfg, case: Case, tmpdir: Path):
        self.cfg, self.case, self.tmpdir = cfg, case, tmpdir
        self.db_path = tmpdir / "agent.sqlite"
        self.vesper_db_path = tmpdir / "vesper.db"
        self.effects: list[str] = []
        self._mono = 0.0
        self.sessions = SessionIds(
            clock=lambda: self._mono, idle_s=self.cfg.session.idle_s
        )
        script = case.context.get("model_script")
        self.llm = (
            ScriptedModel(script=script) if script is not None else None
        )  # None = the real model
        self.conn = self.db = self.backend = self.dispatcher = None
        self.state: StateMachine | None = None
        self.prefs: Prefs | None = None
        self.job_store: JobStore | None = None
        self._replies_iter = iter(case.input.get("replies") or [])
        self._prefs_seeded = False
        self.turn_num = 0
        self.turn_id = self._next_turn_id()
        self.session_id = ""
        self.events: list = []
        self.last_answer: str | None = None

    def _next_turn_id(self) -> str:
        self.turn_num += 1
        return f"{self.case.id}-{self.turn_num}-{uuid.uuid4().hex[:6]}"

    async def open(self) -> None:
        self.conn = await aiosqlite.connect(self.db_path)
        saver = AsyncSqliteSaver(self.conn)
        await saver.setup()

        clock = None
        if "clock" in self.case.context:
            fixed = datetime.fromisoformat(self.case.context["clock"])

            def _fixed_clock() -> datetime:
                return fixed

            clock = _fixed_clock

        self.db = Db(self.vesper_db_path)
        await self.db.open()
        bus = EventBus()
        self.state = StateMachine(bus)

        async def _scripted_reply(_turn_id: str) -> str | None:
            return next(self._replies_iter, None)

        prompts = Prompts(
            bus,
            self.state,
            listen_reply=_scripted_reply if self.case.input.get("replies") else None,
        )
        self.prefs = Prefs(self.db, clock=clock)
        if not self._prefs_seeded:
            for pk, pv in (self.case.context.get("prefs") or {}).items():
                await self.prefs.set(pk, str(pv), "settings")
            self._prefs_seeded = True
        self.job_store = JobStore(self.db, clock=clock)

        async def _noop_notify(_job, _late):
            return None

        job_runner = JobRunner(
            self.job_store, bus, self.cfg.scheduler, notifier=_noop_notify
        )
        registry = Registry()
        register_time_handlers(registry)
        register_calc_handlers(registry)
        register_placeholders(registry, effects=self.effects, skip_set_reminder=True)
        register_reminder_handlers(
            registry, self.prefs, self.job_store, job_runner, effects=self.effects
        )
        register_session_handlers(registry, self.sessions)
        self.dispatcher = Dispatcher(
            registry,
            prompts,
            bus,
            AuditLog(self.db, clock=clock),
            UndoLog(self.db, clock=clock),
            clock=clock,
        )
        tools = tools_for_profile(registry, self.dispatcher, "core")

        self.backend = LangChainBackend(
            self.cfg,
            tools,
            saver,
            llm=self.llm,
            clock=clock,
            sessions=self.sessions,
        )

    async def close(self) -> None:
        if self.db is not None:
            await self.db.close()
            self.db = None
        if self.conn is not None:
            with contextlib.suppress(Exception):
                await self.conn.close()
            self.conn = None

    async def _collect(self, stream) -> None:
        self.events = await collect(stream)
        for ev in self.events:
            if ev.type is T.ANSWER:
                self.last_answer = str(ev.data.get("text", ""))
            if ev.type is T.ERROR and ev.data.get("code") == "model_unavailable":
                raise RuntimeError(
                    "model_unavailable: is llama-server running?"
                )  # an error, never a pass

    async def _pending(self) -> bool:
        return await self.backend.pending_question(self.session_id) is not None

    async def _run_turn(self, text: str) -> None:
        self.turn_id = self._next_turn_id()
        self.session_id = self.sessions.for_turn()
        turn = Turn(id=self.turn_id, session_id=self.session_id, utterance=text)
        assert self.state is not None
        self.state.set(State.THINKING, self.turn_id, reason="eval_turn")
        try:
            await self._collect(
                self.backend.run(
                    self.turn_id, text, session_id=self.session_id, turn=turn
                )
            )
        finally:
            if not await self._pending():
                self.state.set(State.IDLE, self.turn_id, reason="eval_done")
        self.session_id = turn.session_id
        self.sessions.touch()

    async def play(self) -> TurnResult:
        await self.open()
        await self._run_turn(self.case.input["text"])
        for step in self.case.script:
            if "expect_event" in step:
                seen = [e.type.value for e in self.events]
                if step["expect_event"] not in seen:
                    raise AssertionError(
                        f"expected event {step['expect_event']!r}, saw {seen}"
                    )
            elif "reply" in step:
                if not await self._pending():
                    raise AssertionError("script replies, but no question is pending")
                assert self.state is not None
                self.state.set(State.THINKING, self.turn_id, reason="eval_reply")
                try:
                    await self._collect(
                        self.backend.resume(
                            self.turn_id, step["reply"], session_id=self.session_id
                        )
                    )
                finally:
                    if not await self._pending():
                        self.state.set(State.IDLE, self.turn_id, reason="eval_done")
                self.sessions.touch()
            elif "wait_s" in step:
                if (
                    await self._pending()
                    and step["wait_s"] >= self.cfg.timeouts.follow_up_s
                ):
                    await self._collect(
                        self.backend.resume(
                            self.turn_id, None, session_id=self.session_id
                        )
                    )  # the timeout path
                    self.sessions.touch()
            elif "advance_s" in step:
                self._mono += float(step["advance_s"])
            elif step.get("new_session"):
                await self.dispatcher.call(
                    "session.new",
                    {},
                    Turn(id=self.turn_id, session_id=self.session_id),
                )
            elif "turn" in step:
                await self._run_turn(step["turn"])
            elif step.get("restart_daemon"):
                await self.close()
                await self.open()
                recovered = list(await self.backend.pending_threads())
                for tid in recovered:  # start-up recovery
                    for _ in range(MAX_TIMEOUT_RESUMES):
                        if await self.backend.pending_question(tid) is None:
                            break
                        await self._collect(self.backend.resume(tid, None))
                if recovered:
                    self.sessions.new("recovered_after_restart")
            else:
                raise ValueError(f"unknown script step: {step}")
        # What the supervisor does when nobody answers in time.
        for _ in range(MAX_TIMEOUT_RESUMES):
            if not await self._pending():
                break
            await self._collect(
                self.backend.resume(self.turn_id, None, session_id=self.session_id)
            )
            self.sessions.touch()
        parked = await self._pending()
        answer = self.last_answer
        next_ok = (
            await self._next_turn_ok()
            if self.case.expect.next_turn_ok is not None
            else None
        )
        last_input = (
            self.llm.last_input_text() if isinstance(self.llm, ScriptedModel) else None
        )
        jobs_out = (
            [
                {
                    "id": j.id,
                    "kind": j.kind,
                    "status": j.status,
                    "text": j.text,
                    "due_at_utc": j.due_at_utc.isoformat(timespec="seconds"),
                }
                for j in await self.job_store.list_active()
            ]
            if self.job_store is not None
            else []
        )
        prefs_out = await self.prefs.as_dict() if self.prefs is not None else {}
        return TurnResult(
            tool_calls=await self._tool_calls(),
            final_state="AWAITING_REPLY" if parked else "IDLE",
            thread_parked=parked,
            next_turn_ok=next_ok,
            answer=answer,
            last_input_text=last_input,
            side_effects=list(self.effects),
            jobs=jobs_out,
            prefs=prefs_out,
        )

    async def _tool_calls(self) -> list[dict]:
        """Every call the model made, with its real arguments, from the saved conversation."""
        state = await self.backend.agent.aget_state(
            self.backend._config(self.session_id)
        )
        return [
            {"name": c["name"], "args": c["args"]}
            for m in state.values.get("messages", [])
            if isinstance(m, AIMessage)
            for c in m.tool_calls
        ]

    async def _next_turn_ok(self) -> bool:
        """A fresh turn after the case must still work."""
        try:
            await self._run_turn("Say OK.")
        except Exception:  # noqa: BLE001
            return False
        return (
            any(e.type is T.ANSWER for e in self.events)
            and not any(e.type is T.ERROR for e in self.events)
            and not await self._pending()
        )
