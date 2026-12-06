"""Turn `Supervisor` guaranteeing that no turn can ever kill the daemon.

Layer:
    Daemon / Turn Orchestration. Owns one active turn task at a time,
    enforces the whole-turn timeout (`timeouts.turn_s`, default `90.0` s),
    streams events from `AgentBackend` onto `EventBus`, handles `ASK_USER`
    follow-up races (typed reply vs spoken `listen_reply` vs
    `timeouts.follow_up_s`), emits `TRACE`, and always restores `State.IDLE`
    (or `rest_state()`) in `finally`.

Boundaries:
    - Agnostic of whether `backend` is `LangChainBackend` or
      `CompositeBackend`; speaks only `AgentBackend` and `vesper.protocol`.

Feature flags:
    - None; always active.

Concurrency:
    - Runs one turn `asyncio.Task` at a time on the daemon's single `asyncio`
      event loop (`start_text_turn()` returns `False` if already busy).

Invariants:
    - **No turn can kill the daemon:** catches `TimeoutError` and `Exception`,
      emits a recoverable `EventType.ERROR`, calls `on_before_idle()` (to
      drain stale audio), and restores `rest_state()` / `State.IDLE` in
      `finally`.
    - Timed-out `ask_user` prompts still call `backend.resume(turn_id, None)`
      so LangGraph threads are never left parked.

Failure modes:
    - `TimeoutError` emits `error(turn_id, "turn_timeout")`; `CancelledError`
      emits `error(turn_id, "cancelled")` and re-raises; any `Exception` logs
      the traceback and emits `error(turn_id, "internal")`.

Side effects:
    - Emits protocol events on `EventBus`, appends `trace.jsonl`, and
      advances `StateMachine` and `SessionIds`.

References:
    - Design v2.0.6 (Fault isolation & Supervisor), Phase 1 Step 7 Guide v1.2.
"""

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator, Awaitable, Callable

from .agent.backend import AgentBackend
from .bus import EventBus
from .config import Config
from .handlers.ctx import Turn
from .logging import new_turn_id, turn_id_var
from .protocol import Event, EventType, State, error
from .session_ids import SessionIds
from .state import StateMachine
from .trace import Trace

log = logging.getLogger(__name__)


class Supervisor:
    """Runs one `AgentBackend` turn at a time with timeout, HITL resume, and catch-all recovery."""

    def __init__(
        self,
        cfg: Config,
        bus: EventBus,
        state: StateMachine,
        backend: AgentBackend,
        on_before_idle: Callable[[], None] | None = None,
        listen_reply: Callable[[str], Awaitable[str | None]] | None = None,
        sessions: SessionIds | None = None,
        rest_state: Callable[[], State] | None = None,
        on_turn_done: Callable[[str, bool], None] | None = None,
    ):
        """Initialise the turn supervisor with `cfg`, `bus`, `state`, `backend`, and lifecycle hooks."""
        self.cfg, self.bus, self.state, self.backend = cfg, bus, state, backend
        self._on_before_idle = on_before_idle
        self._listen_reply = listen_reply
        self._rest_state_fn = rest_state
        self._on_turn_done = on_turn_done
        self.sessions = sessions or SessionIds(idle_s=cfg.session.idle_s)
        self._task: asyncio.Task | None = None
        self._reply: asyncio.Future[str] | None = None
        self.turn_id: str | None = None
        self.session_id: str | None = None

    def rest_state(self) -> State:
        """Return the state to restore after a turn ends (`IDLE` or `COMMAND_SESSION`)."""
        return self._rest_state_fn() if self._rest_state_fn is not None else State.IDLE

    async def wait_current_turn(self) -> None:
        """Await completion of the active turn task, suppressing any exception."""
        if self._task is not None and not self._task.done():
            with contextlib.suppress(BaseException):
                await self._task

    @property
    def busy(self) -> bool:
        """Return `True` if a turn task is currently running."""
        return self._task is not None and not self._task.done()

    def start_text_turn(
        self,
        text: str,
        turn_id: str | None = None,
        trace: Trace | None = None,
        source: str = "typed",
    ) -> bool:
        """Typed input or an STT result. Returns False if a turn is already running."""
        if self.busy:
            return False
        if turn_id is None:
            self.turn_id = new_turn_id()
        else:
            self.turn_id = turn_id
            turn_id_var.set(turn_id)
        self._task = asyncio.create_task(
            self._run_turn(self.turn_id, text, trace=trace, source=source)
        )
        return True

    def reply(self, text: str) -> None:
        """Deliver a typed reply to an open `ask_user` future, if awaiting one."""
        if self._reply and not self._reply.done():
            self._reply.set_result(text)

    def cancel(self) -> None:
        """Cancel the currently running turn task, if any."""
        if self._task:
            self._task.cancel()

    def _start_stream(self, turn: Turn) -> AsyncIterator[Event]:
        try:
            return self.backend.run(
                turn.id, turn.utterance, session_id=turn.session_id, turn=turn
            )
        except TypeError:
            return self.backend.run(turn.id, turn.utterance)

    def _resume_stream(self, turn: Turn, reply: str | None) -> AsyncIterator[Event]:
        try:
            return self.backend.resume(turn.id, reply, session_id=turn.session_id)
        except TypeError:
            return self.backend.resume(turn.id, reply)

    async def _run_turn(
        self,
        turn_id: str,
        text: str,
        trace: Trace | None = None,
        source: str = "typed",
    ) -> None:
        trace = trace or Trace(turn_id, source=source)
        session_id = self.sessions.for_turn()
        self.session_id = session_id
        turn = Turn(
            id=turn_id,
            session_id=session_id,
            source=source,
            utterance=text,
            trace=trace,
        )
        got_answer = False
        await_total_ms = 0
        ask_count = 0
        try:
            async with asyncio.timeout(self.cfg.timeouts.turn_s):
                self.state.set(State.THINKING, turn_id)
                trace.mark("agent_start")
                stream = self._start_stream(turn)
                while True:
                    question, had_answer = await self._drain(stream, turn_id, trace)
                    self.session_id = turn.session_id
                    got_answer = got_answer or had_answer
                    if question is None:
                        break
                    ask_count += 1
                    stream, wait_ms = await self._ask(turn, question, trace)
                    await_total_ms += wait_ms
            trace.meta["outcome"] = "answer" if got_answer else "error"
        except asyncio.CancelledError:
            trace.meta["outcome"] = "cancelled"
            self.bus.emit(error(turn_id, "cancelled", recoverable=True))
            raise
        except TimeoutError:
            trace.meta["outcome"] = "error"
            self.bus.emit(error(turn_id, "turn_timeout", recoverable=True))
        except Exception:
            trace.meta["outcome"] = "error"
            # the stack trace goes to the log, not the client,
            # Exception is automatically fetched by the method by looking at the exec info
            # and logged along with the message passed
            log.exception("turn failed")
            self.bus.emit(error(turn_id, "internal", recoverable=True))
        finally:
            self.sessions.touch()
            if ask_count > 1:
                trace.marks["await_total_ms"] = await_total_ms
            trace.mark("turn_end")
            self.bus.emit(
                Event(
                    type=EventType.TRACE,
                    turn_id=turn_id,
                    data={"marks": trace.marks, "meta": trace.meta},
                )
            )
            trace.dump(str(self.cfg.state_dir / "trace.jsonl"))
            self._reply = None
            if self._on_before_idle is not None:
                self._on_before_idle()
            target = self.rest_state()
            if target is State.IDLE:
                self.state.force_idle(turn_id)
            else:
                try:
                    self.state.set(target, turn_id, reason="rest_state")
                except Exception:  # noqa: BLE001
                    self.state.force_idle(turn_id)
            if self._on_turn_done is not None:
                with contextlib.suppress(Exception):
                    self._on_turn_done(turn_id, got_answer)

    async def _drain(
        self, stream: AsyncIterator[Event], turn_id, trace: Trace
    ) -> tuple[str | None, bool]:
        """Forward events. Returns (question_text, got_answer)."""
        question = None
        got_answer = False
        async for ev in stream:
            ev.turn_id = turn_id
            if ev.type is EventType.TOKEN and "first_token" not in trace.marks:
                trace.mark("first_token")
            if ev.type is EventType.TOOL_STARTED:
                tool_name = ev.data.get("tool")
                if tool_name:
                    trace.meta["tools"].append(tool_name)
            if ev.type is EventType.ANSWER:
                trace.mark("answer")
                got_answer = True
            if ev.type is EventType.ASK_USER:
                question = ev.data["question"]
                trace.meta["asked"] = True
                ev.data.setdefault("timeout", self.cfg.timeouts.follow_up_s)
            self.bus.emit(ev)
        return question, got_answer

    async def _ask(self, turn: Turn, question: str, trace: Trace | None = None):
        """Wait for a spoken or typed reply, then resume. A timeout still resumes (v1's lesson)."""
        turn_id = turn.id
        self.state.set(State.AWAITING_REPLY, turn_id)
        start_ms = trace.mark("await_start") if trace is not None else 0
        self._reply = asyncio.get_running_loop().create_future()
        reply: str | None = None
        voice_task: asyncio.Task[str | None] | None = (
            asyncio.create_task(self._listen_reply(turn_id))
            if self._listen_reply is not None
            else None
        )
        try:
            if voice_task is None:
                reply = await asyncio.wait_for(
                    self._reply, self.cfg.timeouts.follow_up_s
                )
            else:
                done, pending = await asyncio.wait(
                    {self._reply, voice_task},
                    timeout=self.cfg.timeouts.follow_up_s,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for p in pending:
                    p.cancel()
                if self._reply in done and not self._reply.cancelled():
                    reply = self._reply.result()
                elif voice_task in done and not voice_task.cancelled():
                    with contextlib.suppress(Exception):
                        reply = voice_task.result()
        except TimeoutError:
            reply = None
        finally:
            if voice_task is not None:
                voice_task.cancel()
                with contextlib.suppress(BaseException):
                    await voice_task
            end_ms = trace.mark("await_end") if trace is not None else 0
        self.state.set(State.THINKING, turn_id)
        return self._resume_stream(turn, reply), max(0, end_ms - start_ms)
