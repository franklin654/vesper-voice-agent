import asyncio
import math
import time
from datetime import datetime, timedelta, timezone

import aiosqlite
import pytest
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from vesper.agent.adapters import tools_for_profile
from vesper.agent.langchain_backend import LangChainBackend
from vesper.bus import EventBus
from vesper.config import Config, Features
from vesper.db import Db
from vesper.eval.scripted import ScriptedModel
from vesper.handlers.audit import AuditLog
from vesper.handlers.ctx import HandlerContext, Turn
from vesper.handlers.dispatcher import Dispatcher
from vesper.handlers.placeholders import register_placeholders
from vesper.handlers.registry import Handler, Registry
from vesper.handlers.result import Result
from vesper.handlers.session import register_session_handlers
from vesper.handlers.system.calc import register_calc_handlers
from vesper.handlers.system.time import register_time_handlers
from vesper.handlers.undo import UndoLog
from vesper.prompts import Prompts
from vesper.protocol import EventType, State
from vesper.router.composite import CompositeBackend
from vesper.router.grammar import compile_template, literal_len
from vesper.router.intents import (
    COMMAND_SESSION_INTENT_FILES,
    FILE_INTENT_FILES,
    SCHEDULER_INTENT_FILES,
    SYSTEM_HANDLER_INTENT_FILES,
    WINDOW_INTENT_FILES,
    IntentDef,
    load_intents,
    validate_intents,
)
from vesper.router.normalize import normalize
from vesper.router.slots import (
    Ambiguous,
    Resolved,
    SlotSpec,
    Unresolved,
    default_slot_registry,
)
from vesper.router.tier1 import Tier1Router
from vesper.session_ids import SessionIds
from vesper.state import StateMachine
from vesper.trace import Trace


def test_normalize_examples_from_guide():
    assert (
        normalize("Hey Vesper, could you please set the volume to fifty-five percent!")
        == "set the volume to 55 percent"
    )
    assert normalize("What is seventeen times twenty three?") == "what is 17 times 23"
    assert normalize("copy number two to documents") == "copy number 2 to documents"
    assert normalize("one hundred five") == "105"


def test_normalize_strips_trailing_period_preserving_decimals_and_domains():
    assert normalize("Set the brightness to 100%.") == "set the brightness to 100%"
    assert normalize("Open github.com.") == "open github.com"
    assert normalize("Set timer for 3.5 minutes.") == "set timer for 3.5 minutes"
    assert normalize("What time is it...") == "what time is it"


def test_grammar_templates_from_guide():
    p_copy = compile_template("copy {file} to {folder}")
    m = p_copy.match("copy the budget file to documents reports")
    assert m is not None
    assert m.groupdict() == {
        "file": "the budget file",
        "folder": "documents reports",
    }

    p_media = compile_template("[please] (pause|play) [the] (music|movie)")
    assert p_media.match("pause the movie") is not None
    assert p_media.match("play music") is not None
    assert p_media.match("pause the radio") is None
    assert literal_len("copy {file} to {folder}") == 6


async def test_builtin_slot_resolvers():
    slots = default_slot_registry()
    assert await slots.resolve("42", SlotSpec(type="number")) == Resolved(42)
    assert isinstance(await slots.resolve("abc", SlotSpec(type="number")), Unresolved)

    assert await slots.resolve("50 percent", SlotSpec(type="percent")) == Resolved(50)
    assert await slots.resolve("75%", SlotSpec(type="percent")) == Resolved(75)
    assert isinstance(await slots.resolve("half", SlotSpec(type="percent")), Unresolved)

    assert await slots.resolve("10 minutes", SlotSpec(type="duration")) == Resolved(600)
    assert await slots.resolve(
        "an hour and a half", SlotSpec(type="duration")
    ) == Resolved(5400)
    assert await slots.resolve(
        "2 hours 30 minutes", SlotSpec(type="duration")
    ) == Resolved(9000)
    assert isinstance(
        await slots.resolve("banana", SlotSpec(type="duration")), Unresolved
    )

    assert await slots.resolve("number 2", SlotSpec(type="ordinal")) == Resolved(2)
    assert await slots.resolve("the second one", SlotSpec(type="ordinal")) == Resolved(
        2
    )
    assert await slots.resolve("last", SlotSpec(type="ordinal")) == Resolved("last")

    enum_spec = SlotSpec(type="enum", values=["up", "down"])
    assert await slots.resolve("up", enum_spec) == Resolved("up")
    assert isinstance(await slots.resolve("left", enum_spec), Unresolved)

    assert await slots.resolve("17 times 23", SlotSpec(type="expression")) == Resolved(
        "17*23"
    )
    assert isinstance(
        await slots.resolve("my favourite colour", SlotSpec(type="expression")),
        Unresolved,
    )


def test_intent_loader_validation_checks():
    async def noop(ctx: HandlerContext) -> Result:
        return Result(ok=True, summary="ok")

    reg = Registry()
    reg.register(Handler(id="demo.a", risk="safe", read_only=True, run=noop))
    reg.register(Handler(id="demo.b", risk="reversible", run=noop))
    slots = default_slot_registry()

    # 1. Unknown handler
    with pytest.raises(ValueError, match="unknown handler"):
        validate_intents(
            [
                IntentDef(
                    id="bad.h",
                    handler="missing.h",
                    risk="safe",
                    examples=["a", "b", "c"],
                )
            ],
            reg,
            slots,
        )

    # 2. Risk mismatch
    with pytest.raises(ValueError, match="does not match"):
        validate_intents(
            [
                IntentDef(
                    id="bad.risk",
                    handler="demo.b",
                    risk="safe",
                    examples=["a", "b", "c"],
                )
            ],
            reg,
            slots,
        )

    # 3. Undeclared slot in example
    with pytest.raises(ValueError, match="undeclared slot"):
        validate_intents(
            [
                IntentDef(
                    id="bad.slot",
                    handler="demo.a",
                    risk="safe",
                    examples=["set {n}", "put {n}", "do {n}"],
                )
            ],
            reg,
            slots,
        )

    # 4. Unknown slot type
    with pytest.raises(ValueError, match="unknown type"):
        validate_intents(
            [
                IntentDef(
                    id="bad.type",
                    handler="demo.a",
                    risk="safe",
                    examples=["set {n}", "put {n}", "do {n}"],
                    slots={"n": {"type": "alien"}},
                )
            ],
            reg,
            slots,
        )

    # 5. Bad template syntax
    with pytest.raises(ValueError, match="Unclosed"):
        validate_intents(
            [
                IntentDef(
                    id="bad.tpl",
                    handler="demo.a",
                    risk="safe",
                    examples=["open [broken", "open a", "open b"],
                )
            ],
            reg,
            slots,
        )

    # 6. Duplicate normalized example across two intents
    with pytest.raises(ValueError, match="Duplicate example"):
        validate_intents(
            [
                IntentDef(
                    id="i.one",
                    handler="demo.a",
                    risk="safe",
                    examples=["hello there", "hi one", "hey one"],
                ),
                IntentDef(
                    id="i.two",
                    handler="demo.b",
                    risk="reversible",
                    examples=["Hello there!", "hi two", "hey two"],
                ),
            ],
            reg,
            slots,
        )

    # 7. Fewer than 3 examples
    with pytest.raises(ValueError, match="at least 3"):
        validate_intents(
            [
                IntentDef(
                    id="bad.few",
                    handler="demo.a",
                    risk="safe",
                    examples=["one", "two"],
                )
            ],
            reg,
            slots,
        )


async def test_composite_backend_vertical_slice_and_ambiguous_slot(tmp_path):
    ist = timezone(timedelta(hours=5, minutes=30))
    fixed = datetime(2026, 12, 5, 19, 30, tzinfo=ist)

    db = Db(tmp_path / "vesper.db")
    conn = await aiosqlite.connect(tmp_path / "agent.sqlite")
    try:
        await db.open()
        saver = AsyncSqliteSaver(conn)
        await saver.setup()
        bus = EventBus()
        sm = StateMachine(bus)
        sessions = SessionIds(idle_s=600.0)
        prompts = Prompts(bus, sm)
        reg = Registry()
        register_time_handlers(reg)
        register_calc_handlers(reg)
        register_placeholders(reg)
        register_session_handlers(reg, sessions)

        # Register an ambiguous-slot test handler
        async def pick_item(ctx: HandlerContext, item: str) -> Result:
            return Result(ok=True, summary=f"Picked {item}.")

        reg.register(
            Handler(id="demo.pick", risk="safe", read_only=True, run=pick_item)
        )

        slot_reg = default_slot_registry()
        slot_reg.register(
            "ambig",
            lambda _raw, _spec: Ambiguous(
                candidates=[
                    {"n": 1, "id": "a", "label": "Alpha", "value": "alpha"},
                    {"n": 2, "id": "b", "label": "Beta", "value": "beta"},
                ],
                prompt_text="Which item?",
            ),
        )
        intents = load_intents(
            None,
            reg,
            slot_reg,
            skip_files=SYSTEM_HANDLER_INTENT_FILES
            | WINDOW_INTENT_FILES
            | FILE_INTENT_FILES
            | SCHEDULER_INTENT_FILES
            | COMMAND_SESSION_INTENT_FILES,
        )
        intents.extend(
            validate_intents(
                [
                    IntentDef(
                        id="demo.pick",
                        handler="demo.pick",
                        risk="safe",
                        examples=["pick {item}", "choose {item}", "select {item}"],
                        slots={"item": {"type": "ambig"}},
                    )
                ],
                reg,
                slot_reg,
            )
        )

        disp = Dispatcher(
            reg, prompts, bus, AuditLog(db), UndoLog(db), clock=lambda: fixed
        )
        router = Tier1Router(intents, slot_reg, prompts, bus, select_s=1.0)
        llm = ScriptedModel(script=["say:Hyderabad is famous for biryani."])
        agent = LangChainBackend(
            Config(state_dir=tmp_path),
            tools_for_profile(reg, disp, "core"),
            saver,
            llm=llm,
            clock=lambda: fixed,
            sessions=sessions,
        )
        backend = CompositeBackend(
            router, disp, agent, prompts, bus, Features(router=True)
        )

        # 1. Time answered without LLM
        t1 = Turn(id="t-1", utterance="what time is it", trace=Trace("t-1"))
        evs = [ev async for ev in backend.run("t-1", t1.utterance, turn=t1)]
        assert any(
            e.type is EventType.ANSWER and "7:30 PM" in e.data["text"] for e in evs
        )
        assert llm.calls == 0
        assert {"route_start", "route_end", "tool_start", "tool_end"} <= set(
            t1.trace.marks
        )

        # 2. Spoken arithmetic answered without LLM
        t2 = Turn(id="t-2", utterance="what is seventeen times twenty three?")
        evs2 = [ev async for ev in backend.run("t-2", t2.utterance, turn=t2)]
        assert any(e.type is EventType.ANSWER and e.data["text"] == "391" for e in evs2)
        assert llm.calls == 0

        # 3. General "what is ..." question falls through cleanly to LLM
        t3 = Turn(id="t-3", utterance="what is Hyderabad famous for")
        evs3 = [ev async for ev in backend.run("t-3", t3.utterance, turn=t3)]
        assert any(
            e.type is EventType.ANSWER and "biryani" in e.data["text"] for e in evs3
        )
        assert llm.calls == 1

        # 4. Ambiguous slot opens select prompt and resumes with choice
        q, _ = bus.subscribe()
        sm.set(State.THINKING, "t-4")
        t4 = Turn(id="t-4", utterance="pick something")

        async def run_t4():
            return [ev async for ev in backend.run("t-4", t4.utterance, turn=t4)]

        task = asyncio.create_task(run_t4())
        while (
            await asyncio.wait_for(q.get(), timeout=1.0)
        ).type is not EventType.CANDIDATES:
            pass
        assert sm.get() == State.AWAITING_REPLY.value
        # CompositeBackend.resume routes transcript to the pending prompt first
        _ = [ev async for ev in backend.resume("t-4", "number two")]
        evs4 = await task
        assert any(
            e.type is EventType.ANSWER and e.data["text"] == "Picked beta."
            for e in evs4
        )
        assert llm.calls == 1
    finally:
        await db.close()
        await conn.close()


async def test_router_fallthrough_overhead_under_5ms_p95():
    bus = EventBus()
    sm = StateMachine(bus)
    sessions = SessionIds()
    prompts = Prompts(bus, sm)
    reg = Registry()
    register_time_handlers(reg)
    register_calc_handlers(reg)
    register_placeholders(reg)
    register_session_handlers(reg, sessions)
    slot_reg = default_slot_registry()
    intents = load_intents(
        None,
        reg,
        slot_reg,
        skip_files=SYSTEM_HANDLER_INTENT_FILES
        | WINDOW_INTENT_FILES
        | FILE_INTENT_FILES
        | SCHEDULER_INTENT_FILES
        | COMMAND_SESSION_INTENT_FILES,
    )
    router = Tier1Router(intents, slot_reg, prompts, bus)

    samples_ms: list[float] = []
    for i in range(200):
        t = Turn(id=f"bench-{i}", utterance="tell me about Hyderabad and its history")
        t0 = time.perf_counter()
        dec = await router.route(t)
        samples_ms.append((time.perf_counter() - t0) * 1000.0)
        assert dec.tier == 0

    samples_ms.sort()
    p95 = samples_ms[math.ceil(0.95 * len(samples_ms)) - 1]
    assert p95 < 5.0, f"Router fall-through p95 was {p95:.2f} ms (budget < 5 ms)"
