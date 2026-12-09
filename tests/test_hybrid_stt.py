"""Tests for Phase 2 Step 10: VAD, phrase builder, local recognizer, Sarvam reconnect/replay, and HybridStt."""

import asyncio
import os
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from vesper.bus import EventBus
from vesper.config import Config, Timeouts
from vesper.handlers.ctx import HandlerContext
from vesper.handlers.registry import Handler, Registry
from vesper.handlers.result import Result
from vesper.protocol import EventType as T
from vesper.router.intents import IntentDef, validate_intents
from vesper.router.slots import Resolved, default_slot_registry
from vesper.stt.base import SttResult
from vesper.stt.breaker import CircuitBreaker
from vesper.stt.hybrid import HybridStt, UtteranceBuffer
from vesper.stt.local import (
    UNK_TOKEN,
    PhraseGrammarManager,
    WordConfidence,
    _VoskSession,
    build_phrases,
    evaluate_local_result,
)
from vesper.stt.sarvam import FRAME_SAMPLES, SarvamStt
from vesper.stt.vad import CausalSoftAgc, EnergyVad, SileroVad, WebRtcVad


def _tone_frame(amp: int = 8000) -> bytes:
    t = np.arange(FRAME_SAMPLES, dtype=np.float32) / 16000.0
    sig = (amp * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.int16)
    return sig.tobytes()


def _silence_frame() -> bytes:
    return bytes(FRAME_SAMPLES * 2)


def _sample_intents():
    async def _ok(_ctx: HandlerContext, **_kw) -> Result:
        return Result(ok=True, summary="ok")

    reg = Registry()
    for hid in ("volume.up", "media.pause", "app.open"):
        reg.register(Handler(id=hid, risk="safe", read_only=True, run=_ok))
    sreg = default_slot_registry()
    sreg.register("app", lambda raw, _s: Resolved(raw))
    return validate_intents(
        [
            IntentDef(
                id="volume.up",
                handler="volume.up",
                risk="safe",
                examples=["volume up", "turn up [the] volume", "louder"],
            ),
            IntentDef(
                id="media.pause",
                handler="media.pause",
                risk="safe",
                examples=["pause", "pause [the] music", "pause playback"],
            ),
            IntentDef(
                id="app.open",
                handler="app.open",
                risk="safe",
                examples=["open {app_id}", "launch {app_id}", "start {app_id}"],
                slots={"app_id": {"type": "app"}},
            ),
        ],
        reg,
        sreg,
    )


# --- 1. Phrase builder tests (§10.5) ---


def test_phrase_builder_cap_unk_index_names_and_debounce():
    intents = _sample_intents()
    names_state = [["Firefox", "Konsole", "Dolphin"]]
    now = [100.0]

    phrases = build_phrases(
        intents,
        entity_names=lambda kind, limit: (
            names_state[0][:limit] if kind == "app" else []
        ),
        max_phrases=15,
    )
    assert len(phrases) <= 15
    assert phrases[-1] == UNK_TOKEN
    assert "volume up" in phrases

    mgr = PhraseGrammarManager(
        intents,
        entity_names=lambda kind, limit: (
            names_state[0][:limit] if kind == "app" else []
        ),
        max_phrases=100,
        debounce_s=60.0,
        clock=lambda: now[0],
    )
    assert "open firefox" in mgr.phrases
    assert mgr.phrases[-1] == UNK_TOKEN

    # Update index within debounce window -> does NOT rebuild yet
    names_state[0] = ["Firefox", "Kate"]
    now[0] += 10.0
    mgr.mark_dirty()
    assert "open kate" not in mgr.phrases

    # Advance past 60s, but mark in_turn -> still defers until turn ends
    now[0] += 60.0
    mgr.set_in_turn(True)
    assert mgr.maybe_rebuild() is False
    assert "open kate" not in mgr.phrases

    # Ending turn triggers deferred rebuild
    mgr.set_in_turn(False)
    assert "open kate" in mgr.phrases


# --- 2. Local acceptance rules & VAD tests ---


async def test_local_acceptance_rules_strict():
    # Accepted: no [unk], every word >= 0.7, matches Tier-1
    ok = await evaluate_local_result(
        "volume up",
        [WordConfidence("volume", 0.92), WordConfidence("up", 0.85)],
        confidence_floor=0.7,
        tier1_matches=lambda _t: True,
    )
    assert ok.accepted and ok.text == "volume up"

    # Rejects [unk]
    unk = await evaluate_local_result(
        "volume [unk]",
        [WordConfidence("volume", 0.9), WordConfidence("[unk]", 0.9)],
        confidence_floor=0.7,
        tier1_matches=lambda _t: True,
    )
    assert not unk.accepted and unk.reason == "unk"

    # Rejects low word confidence
    low = await evaluate_local_result(
        "volume up",
        [WordConfidence("volume", 0.95), WordConfidence("up", 0.55)],
        confidence_floor=0.7,
        tier1_matches=lambda _t: True,
    )
    assert not low.accepted and low.reason == "low_confidence"

    # Rejects non-Tier-1 match
    miss = await evaluate_local_result(
        "hello world",
        [WordConfidence("hello", 0.95), WordConfidence("world", 0.95)],
        confidence_floor=0.7,
        tier1_matches=lambda _t: False,
    )
    assert not miss.accepted and miss.reason == "no_tier1_match"


def test_vad_webrtc_and_energy_hangover():
    evad = EnergyVad(rms_threshold=500.0, hangover_ms=240.0, min_speech_ms=80.0)
    assert [e.kind for e in evad.feed(_tone_frame())] == ["speech_start"]
    assert evad.feed(_silence_frame()) == []  # 80 ms
    assert evad.feed(_silence_frame()) == []  # 160 ms
    assert [e.kind for e in evad.feed(_silence_frame())] == ["speech_end"]  # 240 ms

    wvad = WebRtcVad(aggressiveness=2, hangover_ms=300.0)
    # 80 ms silence produces no start
    assert wvad.feed(_silence_frame()) == []


# --- 3. Fake sockets for Sarvam early-open, replay, reconnect-and-replay, HybridStt (§10.5) ---


@dataclass
class _FakeEv:
    event: str
    text: str = ""


class _FakeWs:
    def __init__(
        self,
        *,
        final_text: str = "tell me about hyderabad",
        drop_after_chunks: int | None = None,
    ) -> None:
        self.sent_audio: list[str] = []
        self.pings: int = 0
        self.ended: int = 0
        self.closed = False
        self._final_text = final_text
        self._drop_after = drop_after_chunks
        self._ready = asyncio.Event()

    async def send_realtime_audio_input(self, msg: Any) -> None:
        self.sent_audio.append(msg.audio)
        if self._drop_after is not None and len(self.sent_audio) >= self._drop_after:
            raise ConnectionResetError("simulated mid-utterance drop")
        if len(self.sent_audio) >= 2:
            self._ready.set()

    async def send_realtime_ping(self, _msg: Any) -> None:
        self.pings += 1

    async def send_realtime_end(self, _msg: Any) -> None:
        self.ended += 1

    def __aiter__(self):
        return self._gen()

    async def _gen(self):
        await self._ready.wait()
        yield _FakeEv("vad.speech_start")
        yield _FakeEv("transcript.partial", self._final_text[:8])
        yield _FakeEv("vad.speech_end")
        yield _FakeEv("transcript.final", self._final_text)


class _FakeCm:
    def __init__(self, ws: _FakeWs) -> None:
        self.ws = ws

    async def __aenter__(self) -> _FakeWs:
        return self.ws

    async def __aexit__(self, *_a) -> None:
        self.ws.closed = True


class _FakeSarvamClient:
    def __init__(self, sockets: list[_FakeWs]) -> None:
        self._sockets = list(sockets)
        self.opened: list[_FakeWs] = []
        self.speech_to_text_realtime_streaming = self

    def connect(self, **_kwargs) -> _FakeCm:
        ws = self._sockets.pop(0)
        self.opened.append(ws)
        return _FakeCm(ws)


class _FakeLocalRecognizer:
    def __init__(self, text: str, words: list[WordConfidence]) -> None:
        self._text = text
        self._words = words

    def start_session(self):
        text, words = self._text, self._words

        class _Sess:
            def accept_pcm(self, _pcm: bytes) -> str:
                return text

            def finalize(self):
                return text, words

        return _Sess()


class _FakeOpenRecognizer:
    def __init__(self, text: str | None = "offline whisper transcript") -> None:
        self.text = text
        self.calls: list[bytes] = []

    async def transcribe_pcm(self, pcm_bytes: bytes) -> SttResult:
        self.calls.append(pcm_bytes)
        if self.text is None:
            return SttResult(None, "offline_unavailable", source="offline")
        return SttResult(self.text, "final", source="offline")


def _fill_utterance(
    q: asyncio.Queue, n_speech: int = 3, n_silence: int = 4
) -> list[bytes]:
    frames = [_tone_frame() for _ in range(n_speech)] + [
        _silence_frame() for _ in range(n_silence)
    ]
    for f in frames:
        q.put_nowait(f)
    return frames


async def test_hybrid_local_hit_closes_early_socket_with_zero_audio_sent():
    ws1 = _FakeWs(final_text="should never be used")
    client = _FakeSarvamClient([ws1])
    cfg = Config()
    cloud = SarvamStt(cfg, client=client)
    local = _FakeLocalRecognizer(
        "volume up", [WordConfidence("volume", 0.95), WordConfidence("up", 0.91)]
    )
    hybrid = HybridStt(
        cfg,
        vad=EnergyVad(hangover_ms=240.0),
        local=local,
        cloud=cloud,
        tier1_matches=lambda t: t == "volume up",
    )
    q: asyncio.Queue[bytes] = asyncio.Queue()
    _fill_utterance(q)
    res = await hybrid.transcribe(q, lambda *_a, **_kw: None)
    assert res == SttResult("volume up", "final", source="local")
    assert len(client.opened) == 1
    assert ws1.closed is True
    assert ws1.sent_audio == []  # ZERO audio ever left the device!


async def test_hybrid_local_miss_replays_exact_post_drain_frames():
    ws1 = _FakeWs(final_text="tell me about Hyderabad")
    client = _FakeSarvamClient([ws1])
    cfg = Config()
    cloud = SarvamStt(cfg, client=client)
    # Local returns [unk] -> miss
    local = _FakeLocalRecognizer("[unk]", [WordConfidence("[unk]", 0.9)])
    hybrid = HybridStt(
        cfg,
        vad=EnergyVad(hangover_ms=240.0),
        local=local,
        cloud=cloud,
        tier1_matches=lambda _t: False,
    )
    q: asyncio.Queue[bytes] = asyncio.Queue()
    sent_frames = _fill_utterance(q, n_speech=2, n_silence=3)
    res = await hybrid.transcribe(q, lambda *_a, **_kw: None)
    assert res == SttResult("tell me about Hyderabad", "final", source="cloud")
    # First replayed frame matches the exact first frame read after drain
    from vesper.stt.sarvam import b64

    assert ws1.sent_audio[0] == b64(sent_frames[0])
    assert len(ws1.sent_audio) >= len(sent_frames)


async def test_sarvam_drop_triggers_one_reconnect_and_replay_second_drop_errors():
    # Drop on chunk 2 on ws1 -> reconnects once to ws2 and succeeds
    ws1 = _FakeWs(drop_after_chunks=2)
    ws2 = _FakeWs(final_text="recovered transcript")
    client = _FakeSarvamClient([ws1, ws2])
    breaker = CircuitBreaker(failures=3, cool_off_s=60)
    cloud = SarvamStt(Config(), breaker=breaker, client=client)
    buf = [_tone_frame(), _tone_frame(), _silence_frame()]

    res = await cloud.replay_and_finish(buf, None, lambda *_a, **_kw: None)
    assert res == SttResult("recovered transcript", "final", source="cloud")
    assert len(client.opened) == 2
    assert len(ws2.sent_audio) >= len(buf)

    # Two consecutive drops -> error and counts toward circuit breaker
    ws_a = _FakeWs(drop_after_chunks=1)
    ws_b = _FakeWs(drop_after_chunks=1)
    client2 = _FakeSarvamClient([ws_a, ws_b])
    breaker2 = CircuitBreaker(failures=2, cool_off_s=60)
    cloud2 = SarvamStt(Config(), breaker=breaker2, client=client2)
    res2 = await cloud2.replay_and_finish(buf, None, lambda *_a, **_kw: None)
    assert res2.reason == "error" and res2.text is None
    assert len(client2.opened) == 2
    assert breaker2.allow() is False  # tripped after 2 failures


async def test_open_breaker_uses_offline_open_path_and_emits_degraded():
    breaker = CircuitBreaker(failures=1, cool_off_s=60)
    breaker.record_failure()  # open breaker
    assert breaker.allow() is False

    bus = EventBus()
    client = _FakeSarvamClient([])
    cfg = Config()
    cloud = SarvamStt(cfg, breaker=breaker, client=client)
    open_rec = _FakeOpenRecognizer("explain sqlite wal mode")
    local = _FakeLocalRecognizer("[unk]", [WordConfidence("[unk]", 0.9)])

    hybrid = HybridStt(
        cfg,
        vad=EnergyVad(hangover_ms=240.0),
        local=local,
        cloud=cloud,
        open_local=open_rec,
        bus=bus,
        tier1_matches=lambda _t: False,
    )
    q: asyncio.Queue[bytes] = asyncio.Queue()
    _fill_utterance(q)
    res = await hybrid.transcribe(q, lambda *_a, **_kw: None)
    assert res == SttResult("explain sqlite wal mode", "final", source="offline")
    assert len(open_rec.calls) == 1
    assert hybrid.degraded is True
    assert any(
        e.type is T.HEALTH
        and e.data.get("component") == "stt"
        and e.data.get("status") == "degraded"
        for e in bus._history
    )


async def test_utterance_buffer_hard_cap():
    buf = UtteranceBuffer(max_s=0.24, frame_ms=80.0)
    assert buf.max_frames == 3
    assert buf.append(_tone_frame()) is True
    assert buf.append(_tone_frame()) is True
    assert buf.append(_tone_frame()) is True
    assert buf.at_cap is True
    assert buf.append(_tone_frame()) is False

    # Also verify HybridStt stops at hard_cap_s
    cfg = Config(timeouts=Timeouts(hard_cap_s=0.24))
    open_rec = _FakeOpenRecognizer("capped")
    hybrid = HybridStt(
        cfg,
        vad=EnergyVad(hangover_ms=500.0),
        local=_FakeLocalRecognizer("[unk]", []),
        cloud=None,
        open_local=open_rec,
    )
    q: asyncio.Queue[bytes] = asyncio.Queue()
    for _ in range(10):
        q.put_nowait(_tone_frame())
    res = await hybrid.transcribe(q, lambda *_a, **_kw: None)
    assert res.text == "capped"
    assert len(open_rec.calls[0]) == 3 * FRAME_SAMPLES * 2


@pytest.mark.skipif(
    not Path("models/vad/silero_vad.onnx").exists(),
    reason="silero_vad.onnx not downloaded",
)
async def test_real_silero_vad_latency_and_zero_idle_cpu():
    vad = SileroVad("models/vad/silero_vad.onnx", hangover_ms=300.0)
    frame = _silence_frame()
    lat = []
    for _ in range(40):
        t0 = time.perf_counter()
        vad.feed(frame)
        lat.append((time.perf_counter() - t0) * 1000.0)
    lat.sort()
    p95 = lat[int(0.95 * len(lat))]
    assert p95 < 10.0, (
        f"SileroVad p95={p95:.2f}ms too slow (p50={statistics.median(lat):.2f}ms)"
    )

    cpu0 = os.times()
    t0 = time.perf_counter()
    await asyncio.sleep(0.4)
    cpu1 = os.times()
    idle_cores = ((cpu1.user - cpu0.user) + (cpu1.system - cpu0.system)) / (
        time.perf_counter() - t0
    )
    assert idle_cores < 0.05


def test_vosk_session_accumulates_mid_utterance_results():
    import json

    class _FakeKaldi:
        def __init__(self) -> None:
            self._step = 0

        def AcceptWaveform(self, _pcm: bytes) -> bool:
            self._step += 1
            return self._step == 1  # finalized chunk during hangover

        def Result(self) -> str:
            return json.dumps(
                {
                    "text": "what time is it",
                    "result": [
                        {"word": "what", "conf": 0.99},
                        {"word": "time", "conf": 0.98},
                        {"word": "is", "conf": 0.97},
                        {"word": "it", "conf": 0.96},
                    ],
                }
            )

        def PartialResult(self) -> str:
            return json.dumps({"partial": ""})

        def FinalResult(self) -> str:
            return json.dumps({"text": ""})

    sess = _VoskSession(_FakeKaldi())
    assert sess.accept_pcm(_tone_frame()) == "what time is it"
    assert sess.accept_pcm(_silence_frame()) == "what time is it"
    text, words = sess.finalize()
    assert text == "what time is it"
    assert [w.word for w in words] == ["what", "time", "is", "it"]


def test_causal_soft_agc_boosts_quiet_speech_and_passes_loud_unchanged():
    agc = CausalSoftAgc()
    # Loud frame (amp=8000, RMS ~ 5657 >= 3000) passes through bit-identical
    loud = _tone_frame(amp=8000)
    assert agc.process(loud) == loud

    # Quiet speech (amp=400, RMS ~ 283) gets boosted cleanly without clipping
    agc.reset()
    agc.process(_silence_frame())
    quiet = _tone_frame(amp=400)
    out = agc.process(quiet)
    arr = np.frombuffer(out, dtype=np.int16)
    peak = int(np.max(np.abs(arr)))
    assert peak > 1500 and peak <= 28000


async def test_replay_and_finish_sends_realtime_end():
    ws1 = _FakeWs(final_text="explain circuit breakers")
    client = _FakeSarvamClient([ws1])
    cloud = SarvamStt(Config(), client=client)
    res = await cloud.replay_and_finish(
        [_tone_frame(), _tone_frame()],
        None,
        lambda *_a, **_kw: None,
        already_ended=True,
    )
    assert res.text == "explain circuit breakers"
    assert ws1.ended == 1
