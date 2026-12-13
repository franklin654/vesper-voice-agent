"""Tier-1 deterministic grammar router with specificity tie-breaking and disambiguation.

Layer:
    Router (Tier 1). Normalises incoming utterances, matches them against
    compiled YAML intent templates, evaluates optional runtime guards,
    resolves slots via `SlotRegistry`, and prompts via `Prompts` when a slot
    returns `Ambiguous`.

Boundaries:
    - Never executes handlers directly; returns a `RouteDecision` to
      `CompositeBackend`.

Feature flags:
    - Gated by `features.router`.

Concurrency:
    - Async-only on the daemon's `asyncio` event loop.

Invariants:
    - Multi-intent ties require the winner to exceed the runner-up by at
      least `MIN_LITERAL_MARGIN = 3` literal characters; closer ties fall
      through to Tier 2 / Tier 3 (`RouteDecision.agent()`).
    - Slots are pre-resolved before tie-breaking so an intent whose typed
      slot fails (e.g. `open {url}` on `"open firefox"`) never blocks a valid
      intent.
    - Emits `EventType.ROUTE_DECISION` and records `route_start` / `route_end`
      trace marks on every `route()` call.

Failure modes:
    - Cancelled or timed-out disambiguation prompts return a cancelled
      `RouteDecision` (preventing unwanted LLM fall-through).

Side effects:
    - Emits `ROUTE_DECISION` events, logs route decisions, and opens `select`
      prompts on `Ambiguous` slots.

References:
    - Design v2.0.6 (Router), Phase 2 Guide v2.0.6 (§3.3).
"""

import inspect
import logging
from collections.abc import Awaitable, Callable
from typing import Any

from ..bus import EventBus
from ..handlers.ctx import Turn
from ..prompts import PromptAborted, Prompts
from ..protocol import route_decision
from .decision import RouteDecision
from .intents import CompiledIntent
from .normalize import normalize
from .slots import Ambiguous, Resolved, SlotRegistry, Unresolved

log = logging.getLogger(__name__)

MIN_LITERAL_MARGIN = 3


class Tier1Router:
    """Matches normalized utterances against compiled YAML intent templates."""

    def __init__(
        self,
        intents: list[CompiledIntent],
        slots: SlotRegistry,
        prompts: Prompts,
        bus: EventBus,
        *,
        select_s: float = 15.0,
        guards: dict[str, Callable[[], Awaitable[bool] | bool]] | None = None,
    ):
        """Initialise the Tier-1 router with compiled intents, slots, `select_s` (seconds), and guards."""
        self.intents = intents
        self.slots = slots
        self.prompts = prompts
        self.bus = bus
        self.select_s = select_s
        self.guards = dict(guards or {})

    async def matches_resolved(self, utterance: str) -> bool:
        """Return True iff `utterance` matches a single Tier-1 intent with all slots resolved (no prompts)."""
        norm = normalize(utterance)
        if not norm:
            return False
        matches: list[tuple[int, CompiledIntent, dict[str, str]]] = []
        for intent in self.intents:
            if intent.definition.guard is not None:
                guard_fn = self.guards.get(intent.definition.guard)
                if guard_fn is None:
                    continue
                ok_guard = guard_fn()
                if inspect.isawaitable(ok_guard):
                    ok_guard = await ok_guard
                if not ok_guard:
                    continue
            best_len = -1
            best_groups: dict[str, str] | None = None
            for ex in intent.examples:
                m = ex.pattern.match(norm)
                if m is not None and ex.literal_len > best_len:
                    best_len = ex.literal_len
                    best_groups = m.groupdict()
            if best_groups is not None:
                matches.append((best_len, intent, best_groups))
        if not matches:
            return False
        viable: list[int] = []
        for lit_len, intent, raw_slots in matches:
            ok = True
            for slot_name, raw_val in raw_slots.items():
                outcome = await self.slots.resolve(raw_val, intent.slots[slot_name])
                if not isinstance(outcome, Resolved):
                    ok = False
                    break
            if ok:
                viable.append(lit_len)
        if not viable:
            return False
        if len(viable) > 1:
            viable.sort(reverse=True)
            if viable[0] - viable[1] < MIN_LITERAL_MARGIN:
                return False
        return True

    async def route(self, turn: Turn) -> RouteDecision:
        """Match `turn.utterance` against Tier-1 intents, emitting `ROUTE_DECISION` and trace marks."""
        if turn.trace is not None:
            turn.trace.mark("route_start")
        try:
            dec = await self._match(turn)
        finally:
            if turn.trace is not None:
                turn.trace.mark("route_end")

        if turn.trace is not None:
            turn.trace.meta["route_tier"] = dec.tier
            if dec.intent is not None:
                turn.trace.meta["intent"] = dec.intent

        self.bus.emit(route_decision(turn.id, dec.tier, dec.intent, dec.confidence))
        log.info(
            "route decision: tier=%d intent=%s conf=%.2f cancelled=%s",
            dec.tier,
            dec.intent,
            dec.confidence,
            dec.cancelled,
            extra={
                "data": {
                    "tier": dec.tier,
                    "intent": dec.intent,
                    "confidence": dec.confidence,
                    "cancelled": dec.cancelled,
                }
            },
        )
        return dec

    async def _match(self, turn: Turn) -> RouteDecision:
        norm = normalize(turn.utterance)
        if not norm:
            return RouteDecision.agent()

        # Best match (highest literal_len) per intent.
        matches: list[tuple[int, CompiledIntent, dict[str, str]]] = []
        for intent in self.intents:
            if intent.definition.guard is not None:
                guard_fn = self.guards.get(intent.definition.guard)
                if guard_fn is None:
                    continue
                ok_guard = guard_fn()
                if inspect.isawaitable(ok_guard):
                    ok_guard = await ok_guard
                if not ok_guard:
                    continue
            best_len = -1
            best_groups: dict[str, str] | None = None
            for ex in intent.examples:
                m = ex.pattern.match(norm)
                if m is not None and ex.literal_len > best_len:
                    best_len = ex.literal_len
                    best_groups = m.groupdict()
            if best_groups is not None:
                matches.append((best_len, intent, best_groups))

        if not matches:
            return RouteDecision.agent()

        # Pre-resolve slots (without prompting yet) so intents whose typed slots fail
        # (e.g. `open {url}` on "open firefox") do not block or tie a valid intent.
        viable: list[tuple[int, CompiledIntent, dict[str, str], dict[str, Any]]] = []
        for lit_len, intent, raw_slots in matches:
            outcomes: dict[str, Any] = {}
            failed = False
            for slot_name, raw_val in raw_slots.items():
                spec = intent.slots[slot_name]
                outcome = await self.slots.resolve(raw_val, spec)
                if isinstance(outcome, Unresolved):
                    failed = True
                    break
                outcomes[slot_name] = outcome
            if not failed:
                viable.append((lit_len, intent, raw_slots, outcomes))

        if not viable:
            return RouteDecision.agent()

        # Multi-intent tie-breaker: winner must beat runner-up by >= 3 literal chars.
        if len(viable) > 1:
            viable.sort(key=lambda item: item[0], reverse=True)
            if viable[0][0] - viable[1][0] < MIN_LITERAL_MARGIN:
                return RouteDecision.agent()

        _, chosen_intent, raw_slots, outcomes = viable[0]
        resolved_args: dict[str, Any] = {}
        for slot_name, outcome in outcomes.items():
            if isinstance(outcome, Resolved):
                resolved_args[slot_name] = outcome.value
                continue
            if isinstance(outcome, Ambiguous):
                try:
                    picked = await self.prompts.open(
                        "select",
                        turn.id,
                        outcome.prompt_text,
                        options=outcome.candidates,
                        expires_s=self.select_s,
                    )
                except PromptAborted:
                    return RouteDecision(
                        tier=1,
                        intent=chosen_intent.definition.id,
                        handler_id=chosen_intent.definition.handler,
                        confidence=1.0,
                        slots=dict(raw_slots),
                        cancelled=True,
                        cancel_reason="Cancelled.",
                    )
                if picked is None:
                    return RouteDecision(
                        tier=1,
                        intent=chosen_intent.definition.id,
                        handler_id=chosen_intent.definition.handler,
                        confidence=1.0,
                        slots=dict(raw_slots),
                        cancelled=True,
                        cancel_reason="Cancelled.",
                    )
                resolved_args[slot_name] = (
                    picked.get("value", picked.get("id", picked))
                    if isinstance(picked, dict)
                    else picked
                )

        return RouteDecision(
            tier=1,
            intent=chosen_intent.definition.id,
            handler_id=chosen_intent.definition.handler,
            confidence=1.0,
            slots=dict(raw_slots),
            args=resolved_args,
        )
