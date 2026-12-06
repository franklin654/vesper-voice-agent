"""Composite `AgentBackend` placing Tier-1 and Tier-2 routers ahead of the Tier-3 LLM.

Layer:
    Router / Orchestration. Implements `AgentBackend` so `Supervisor` stays
    agnostic of whether a turn was handled by Tier-1 grammar, Tier-2 semantic
    matching, or the Tier-3 `LangChainBackend`.

Boundaries:
    - Never calls `Handler.run` directly; every routed intent executes via
      `Dispatcher.call()`.
    - Never leaks LangChain or router internals past the `AgentBackend`
      protocol.

Feature flags:
    - `flags.router` enables Tier-1 routing; `flags.semantic_router` enables
      Tier-2 fallback when Tier 1 returns `tier == 0`.

Concurrency:
    - Async-only on the daemon's single `asyncio` event loop.

Invariants:
    - Execution order: Tier 1 (`router.route`) -> Tier 2
      (`semantic_router.route`, if `tier == 0` and not cancelled) -> Tier 3
      (`agent.run`, if still `tier == 0` or `handler_id is None`).
    - Cancelled disambiguation prompts return an `EventType.ANSWER` without
      falling through to the LLM.
    - `resume()` first tries `prompts.on_transcript(reply)` for mid-turn
      prompts before delegating to `agent.resume()`.

Failure modes:
    - Handler failures are converted into `Result.error_` by `Dispatcher` and
      yielded as `TOOL_FINISHED(ok=False)` + `ANSWER`.

Side effects:
    - Emits `TOOL_STARTED`, `TOOL_FINISHED`, and `ANSWER` events; delegates
      tool side effects to `Dispatcher.call()`.

References:
    - Design v2.0.6 (Router tiers), Phase 2 Guide v2.0.6 (§1, §9).
"""

from collections.abc import AsyncIterator
from typing import Any

from ..agent.langchain_backend import summarize
from ..bus import EventBus
from ..config import Features
from ..handlers.ctx import Turn
from ..handlers.dispatcher import Dispatcher
from ..prompts import Prompts
from ..protocol import Event, EventType
from .decision import RouteDecision


class CompositeBackend:
    """Implements `AgentBackend` so Supervisor stays agnostic of router vs. LLM."""

    def __init__(
        self,
        router: Any,
        dispatcher: Dispatcher,
        agent: Any,
        prompts: Prompts,
        bus: EventBus,
        flags: Features,
        *,
        semantic_router: Any = None,
    ):
        """Initialise `CompositeBackend` with Tier-1/2 routers, `Dispatcher`, and Tier-3 `agent`."""
        self.router = router
        self.semantic_router = semantic_router
        self.dispatcher = dispatcher
        self.agent = agent
        self.prompts = prompts
        self.bus = bus
        self.flags = flags

    async def run(
        self,
        turn_id: str,
        user_text: str,
        *,
        session_id: str | None = None,
        turn: Turn | None = None,
    ) -> AsyncIterator[Event]:
        """Route `user_text` through Tier 1 -> Tier 2 -> Tier 3 and yield protocol events."""
        active_turn = turn or Turn(
            id=turn_id,
            session_id=session_id or turn_id,
            utterance=user_text,
        )
        dec = (
            await self.router.route(active_turn)
            if self.flags.router
            else RouteDecision.agent()
        )
        if (
            self.flags.router
            and not dec.cancelled
            and dec.tier == 0
            and self.flags.semantic_router
            and self.semantic_router is not None
        ):
            dec = await self.semantic_router.route(active_turn)
        if dec.cancelled:
            yield Event(
                type=EventType.ANSWER,
                data={"text": dec.cancel_reason or "Cancelled."},
            )
            return
        if dec.tier == 0 or dec.handler_id is None:
            async for ev in self.agent.run(
                turn_id,
                user_text,
                session_id=active_turn.session_id,
                turn=active_turn,
            ):
                yield ev
            return

        yield Event(
            type=EventType.TOOL_STARTED,
            data={
                "tool": dec.handler_id,
                "args_summary": summarize(dec.args) if dec.args else "",
            },
        )
        result = await self.dispatcher.call(dec.handler_id, dec.args, active_turn)
        yield Event(
            type=EventType.TOOL_FINISHED,
            data={
                "tool": dec.handler_id,
                "ok": result.ok,
                "result_summary": summarize(result.summary),
            },
        )
        yield Event(type=EventType.ANSWER, data={"text": result.summary})

    async def resume(
        self,
        turn_id: str,
        reply: str | None,
        *,
        session_id: str | None = None,
    ) -> AsyncIterator[Event]:
        """Deliver `reply` to an active `Prompts` prompt if open, else resume `agent`."""
        if reply is not None and self.prompts.on_transcript(reply):
            return
        async for ev in self.agent.resume(turn_id, reply, session_id=session_id):
            yield ev

    async def pending_question(self, thread_id: str) -> str | None:
        """Delegate `pending_question` to the wrapped Tier-3 `agent`."""
        return await self.agent.pending_question(thread_id)

    async def pending_threads(self) -> list[str]:
        """Delegate `pending_threads` to the wrapped Tier-3 `agent`."""
        return await self.agent.pending_threads()

    async def estimate_tokens(self, thread_id: str) -> int:
        """Delegate `estimate_tokens` to the wrapped Tier-3 `agent`."""
        return await self.agent.estimate_tokens(thread_id)
