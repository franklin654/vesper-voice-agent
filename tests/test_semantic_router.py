"""Tests for Phase 2 Step 9: Tier-2 semantic router eligibility, bands, cache, and ONNX checks."""

import asyncio
import os
import statistics
import time
from pathlib import Path

import numpy as np
import pytest

from vesper.bus import EventBus
from vesper.db import Db
from vesper.handlers.ctx import HandlerContext, Turn
from vesper.handlers.registry import Handler, Registry
from vesper.handlers.result import Result
from vesper.prompts import Prompts
from vesper.protocol import EventType as T
from vesper.protocol import State
from vesper.router.intents import IntentDef, validate_intents
from vesper.router.semantic import (
    OnnxEmbedder,
    SemanticRouter,
    _expand_template_for_embedding,
    extract_typed_slots,
    is_tier2_eligible,
)
from vesper.router.slots import Resolved, SlotSpec, default_slot_registry
from vesper.state import StateMachine


class _StubEmbedder:
    """Deterministic unit-test embedder returning preset normalized vectors."""

    def __init__(self, vectors: dict[str, list[float]], model_id: str = "stub:v1"):
        self._vectors = vectors
        self._model_id = model_id
        self.calls: list[list[str]] = []

    @property
    def model_id(self) -> str:
        return self._model_id

    def embed_texts(self, texts: list[str], *, is_query: bool = False) -> np.ndarray:
        self.calls.append(list(texts))
        rows = []
        for t in texts:
            v = np.array(self._vectors.get(t, [0.0, 0.0, 0.0, 1.0]), dtype=np.float32)
            norm = float(np.linalg.norm(v))
            rows.append(v / norm if norm > 0 else v)
        return np.vstack(rows).astype(np.float32)


def _make_intents():
    async def _noop(_ctx: HandlerContext, **_kw) -> Result:
        return Result(ok=True, summary="ok")

    reg = Registry()
    for hid, risk in [
        ("media.pause", "safe"),
        ("volume.mute", "safe"),
        ("volume.set", "safe"),
        ("window.close", "destructive"),
        ("app.open", "safe"),
        ("files.search", "safe"),
        ("timer.set", "reversible"),
    ]:
        reg.register(Handler(id=hid, risk=risk, read_only=(risk == "safe"), run=_noop))

    sreg = default_slot_registry()
    sreg.register("app", lambda raw, _s: Resolved(raw))

    defs = [
        IntentDef(
            id="media.pause",
            handler="media.pause",
            risk="safe",
            examples=["pause the music", "pause playback", "pause"],
            semantic=True,
        ),
        IntentDef(
            id="volume.mute",
            handler="volume.mute",
            risk="safe",
            examples=["mute the sound", "mute volume", "silence audio"],
            semantic=True,
        ),
        IntentDef(
            id="volume.set",
            handler="volume.set",
            risk="safe",
            examples=[
                "set volume to {level}",
                "volume {level}",
                "change volume to {level}",
            ],
            slots={"level": {"type": "percent"}},
            semantic=True,
        ),
        IntentDef(
            id="window.close",
            handler="window.close",
            risk="destructive",
            examples=["close window", "close this window", "shut window"],
            semantic=True,
        ),
        IntentDef(
            id="app.open",
            handler="app.open",
            risk="safe",
            examples=["open {app_id}", "launch {app_id}", "start {app_id}"],
            slots={"app_id": {"type": "app"}},
            semantic=True,
        ),
        IntentDef(
            id="files.search",
            handler="files.search",
            risk="safe",
            examples=["find {query}", "locate {query}", "search files for {query}"],
            slots={"query": {"type": "text"}},
            semantic=True,
        ),
        IntentDef(
            id="timer.set",
            handler="timer.set",
            risk="reversible",
            examples=[
                "set a timer for {duration_s}",
                "start a timer for {duration_s}",
                "timer for {duration_s}",
            ],
            slots={"duration_s": {"type": "duration"}},
            semantic=True,
        ),
    ]
    return validate_intents(defs, reg, sreg)


async def test_eligibility_excludes_destructive_entity_and_free_text():
    intents = _make_intents()
    by_id = {it.definition.id: it for it in intents}
    assert is_tier2_eligible(by_id["media.pause"]) is True
    assert is_tier2_eligible(by_id["volume.set"]) is True
    assert is_tier2_eligible(by_id["timer.set"]) is True
    # Destructive NEVER eligible even with semantic=True
    assert is_tier2_eligible(by_id["window.close"]) is False
    # Entity slot NEVER eligible even with semantic=True
    assert is_tier2_eligible(by_id["app.open"]) is False
    # Free text slot NEVER eligible even with semantic=True
    assert is_tier2_eligible(by_id["files.search"]) is False


async def test_destructive_never_runs_even_at_score_1_and_off_before_build():
    intents = _make_intents()
    bus = EventBus()
    sm = StateMachine(bus)
    sm.set(State.THINKING, "t", reason="test")
    prompts = Prompts(bus, sm)

    # Identical unit vector for "close window" and query -> score would be 1.0 if eligible!
    emb = _StubEmbedder(
        {
            "close window": [1.0, 0.0, 0.0, 0.0],
            "pause the music": [0.0, 1.0, 0.0, 0.0],
            "mute the sound": [0.0, 0.0, 1.0, 0.0],
            "hold the song": [0.0, 1.0, 0.0, 0.0],
        }
    )
    sr = SemanticRouter(intents, emb, prompts, bus, accept=0.80, ask=0.60)

    # Before build_index(), Tier 2 is off (falls through to agent)
    assert sr.ready is False
    d_pre = await sr.route(Turn(id="t-pre", utterance="hold the song"))
    assert d_pre.tier == 0

    await sr.build_index()
    assert sr.ready is True

    # Destructive "close window" still falls through (never eligible)
    d_dest = await sr.route(Turn(id="t-dest", utterance="close window"))
    assert d_dest.tier == 0

    # Eligible safe intent runs at tier 2
    d_ok = await sr.route(Turn(id="t-ok", utterance="hold the song"))
    assert d_ok.tier == 2 and d_ok.intent == "media.pause"


async def test_middle_band_opens_select_prompt_and_respects_choice():
    intents = _make_intents()
    bus = EventBus()
    sm = StateMachine(bus)
    sm.set(State.THINKING, "t", reason="test")
    replies = iter(["2"])

    async def _reply(_tid: str) -> str | None:
        return next(replies, None)

    prompts = Prompts(bus, sm, listen_reply=_reply)
    # Query sits between pause (0.78) and mute (0.76) -> middle band (ask=0.60..accept=0.85)
    emb = _StubEmbedder(
        {
            "pause the music": [1.0, 0.0, 0.0, 0.0],
            "mute the sound": [0.0, 1.0, 0.0, 0.0],
            "quiet pause": [0.78, 0.76, 0.0, 0.0],
        }
    )
    sr = SemanticRouter(intents, emb, prompts, bus, accept=0.85, ask=0.60)
    await sr.build_index()

    dec = await sr.route(Turn(id="t-mid", utterance="quiet pause"))
    assert any(e.type is T.CANDIDATES for e in bus._history)
    assert dec.tier == 2 and dec.intent == "volume.mute"


async def test_sqlite_embedding_cache_avoids_reembedding(tmp_path):
    intents = _make_intents()
    db = Db(tmp_path / "vesper.db")
    await db.open()
    try:
        bus = EventBus()
        sm = StateMachine(bus)
        prompts = Prompts(bus, sm)
        emb = _StubEmbedder({"pause the music": [0.0, 1.0, 0.0, 0.0]})

        sr1 = SemanticRouter(intents, emb, prompts, bus, db=db)
        await sr1.build_index()
        assert sr1.last_embedded_count > 0
        first_calls = len(emb.calls)

        # Second SemanticRouter against the same DB should hit 100% SQLite cache
        sr2 = SemanticRouter(intents, emb, prompts, bus, db=db)
        await sr2.build_index()
        assert sr2.last_embedded_count == 0
        assert len(emb.calls) == first_calls
    finally:
        await db.close()


def test_typed_slot_extraction_and_missing_required_slot_refusal():
    intents = _make_intents()
    by_id = {it.definition.id: it for it in intents}
    assert extract_typed_slots("drop sound to 35 percent", by_id["volume.set"]) == {
        "level": 35
    }
    assert extract_typed_slots("drop sound a little", by_id["volume.set"]) is None
    assert extract_typed_slots("count down 5 minutes", by_id["timer.set"]) == {
        "duration_s": 300
    }
    assert extract_typed_slots("start a countdown", by_id["timer.set"]) is None


@pytest.mark.skipif(
    not Path("models/embed/bge-small-en-v1.5/model_quantized.onnx").exists(),
    reason="bge-small-en-v1.5 ONNX model not downloaded",
)
async def test_real_onnx_embedder_latency_under_30ms_and_zero_idle_cpu():
    emb = OnnxEmbedder("models/embed/bge-small-en-v1.5")
    # Warm once
    emb.embed_texts(["warm up utterance"], is_query=True)

    lat_ms = []
    for _ in range(30):
        t0 = time.perf_counter()
        v = emb.embed_texts(["could you lower the speaker volume a bit"], is_query=True)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
        assert v.shape[0] == 1 and abs(float(np.linalg.norm(v[0])) - 1.0) < 1e-4

    lat_ms.sort()
    p95 = lat_ms[int(0.95 * len(lat_ms))]
    p50 = statistics.median(lat_ms)
    assert p95 < 30.0, f"ONNX embed p95={p95:.2f}ms >= 30ms (p50={p50:.2f}ms)"

    cpu0 = os.times()
    t0 = time.perf_counter()
    await asyncio.sleep(0.5)
    cpu1 = os.times()
    idle_cores = ((cpu1.user - cpu0.user) + (cpu1.system - cpu0.system)) / (
        time.perf_counter() - t0
    )
    assert idle_cores < 0.05, f"ONNX idle CPU too high: {idle_cores:.3f} cores"


def test_expand_template_avoids_duplicate_percent():
    phrases = _expand_template_for_embedding(
        "set [the] brightness to {level} [percent]",
        {"level": SlotSpec(type="percent")},
    )
    assert phrases == ["set the brightness to 50 percent"]
    phrases_plain = _expand_template_for_embedding(
        "set volume to {level}",
        {"level": SlotSpec(type="percent")},
    )
    assert phrases_plain == ["set volume to 50 percent"]
