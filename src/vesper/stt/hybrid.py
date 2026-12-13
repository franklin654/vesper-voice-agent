"""Hybrid local-first STT (`HybridStt`): VAD + closed-grammar Vosk -> Sarvam replay -> Whisper.

Layer:
    STT / Hybrid Orchestration. Implements `Stt` by capturing post-drain
    frames locally through `Vad` and `LocalCommandRecognizer`, closing the
    early-opened cloud socket unused on a high-confidence Tier-1 local hit,
    or replaying buffered frames to `SarvamStt` (or falling back to
    `OfflineOpenRecognizer` when offline).

Boundaries:
    - Audio/STT orchestration only; queries `tier1_matches` read-only without
      executing handlers.

Feature flags:
    - Gated by `features.local_stt` (default `False` pending audio eval
      calibration; ADR 0006 Part 2).

Concurrency:
    - Async on the daemon's `asyncio` event loop; runs Vosk on
      `local_stt_pool` and `faster-whisper` on `whisper_pool`.

Invariants:
    - Always closes any unused `EarlyCloudSession` and notifies
      `on_turn_active(False)` in `finally` (so `PhraseGrammarManager` never
      rebuilds mid-turn).
    - Emits `EventType.HEALTH(component="stt", status="degraded"|"ok")` on
      cloud availability transitions.

Failure modes:
    - Cloud errors or an open `CircuitBreaker` fall back cleanly to
      `open_local` (`faster-whisper`), returning `offline_unavailable` if no
      offline model is loaded.

Side effects:
    - Opens/closes Sarvam WebSockets, runs local STT/VAD inference, and emits
      `HEALTH` events.

References:
    - Phase 2 Guide v2.0.6 (§10.3–§10.4), ADR 0006 (Part 2).
"""

import asyncio
import contextlib
import logging
from collections.abc import Callable
from typing import Any

import numpy as np

from ..bus import EventBus
from ..config import Config
from ..protocol import Event, EventType
from .base import SttResult
from .local import (
    DEFAULT_CONFIDENCE_FLOOR,
    LocalCommandRecognizer,
    LocalDecision,
    OpenRecognizer,
    Tier1CheckFn,
    evaluate_local_result,
    local_stt_pool,
)
from .sarvam import FRAME_MS, EarlyCloudSession, _to_pcm_bytes
from .vad import CausalSoftAgc, Vad

log = logging.getLogger(__name__)


class UtteranceBuffer:
    """Bounded post-drain PCM frame buffer capped at `max_s`."""

    def __init__(self, max_s: float = 30.0, frame_ms: float = FRAME_MS) -> None:
        """Initialise the buffer capped at `max_s` seconds of `frame_ms`-long frames."""
        self.max_s = float(max_s)
        self.frame_ms = float(frame_ms)
        self.max_frames = max(1, int((self.max_s * 1000.0) / self.frame_ms))
        self.frames: list[bytes] = []

    @property
    def at_cap(self) -> bool:
        """Return `True` once the buffer has reached `max_frames`."""
        return len(self.frames) >= self.max_frames

    @property
    def duration_s(self) -> float:
        """Return buffered audio duration in seconds."""
        return (len(self.frames) * self.frame_ms) / 1000.0

    def append(self, frame: Any) -> bool:
        """Append one PCM frame if below cap; returns `False` when full."""
        if self.at_cap:
            return False
        self.frames.append(_to_pcm_bytes(frame))
        return True

    def pcm_bytes(self) -> bytes:
        """Concatenate all buffered frames into one int16 PCM byte buffer."""
        return b"".join(self.frames)


class HybridStt:
    """Local-first STT implementing the Phase 1 `Stt` Protocol.

    1. Opens the cloud socket early (if healthy) with zero audio sent.
    2. Captures post-drain frames through local VAD + closed-grammar recognizer.
    3. On local hit: closes early cloud socket unused -> returns `source="local"`.
    4. On local miss:
       - If cloud breaker allows: replays buffered frames -> `source="cloud"`.
       - Otherwise (offline / breaker open): emits `health(stt, degraded)` and runs
         the local offline open recognizer (faster-whisper) -> `source="offline"`.
    """

    def __init__(
        self,
        cfg: Config,
        *,
        vad: Vad,
        local: LocalCommandRecognizer,
        cloud: Any | None = None,
        open_local: OpenRecognizer | None = None,
        bus: EventBus | None = None,
        tier1_matches: Tier1CheckFn | None = None,
        confidence_floor: float = DEFAULT_CONFIDENCE_FLOOR,
        pace_factor: float = 0.0,
        on_turn_active: Callable[[bool], None] | None = None,
    ) -> None:
        """Initialise `HybridStt` with local VAD/Vosk, optional cloud `SarvamStt`, and offline Whisper."""
        self.cfg = cfg
        self.vad = vad
        self.local = local
        self.cloud = cloud
        self.open_local = open_local
        self.bus = bus
        self.tier1_matches = tier1_matches
        self.confidence_floor = confidence_floor
        self.pace_factor = pace_factor
        self._on_turn_active = on_turn_active
        self._degraded = False
        self._prepared_early: EarlyCloudSession | None = None
        self._agc = CausalSoftAgc()

    @property
    def degraded(self) -> bool:
        """Return `True` when cloud STT is currently degraded / offline."""
        return self._degraded

    def cloud_ok(self) -> bool:
        """Return `True` if a cloud backend is configured and its circuit breaker allows calls."""
        if self.cloud is None:
            return False
        breaker = getattr(self.cloud, "breaker", None)
        return True if breaker is None else bool(breaker.allow())

    def _set_degraded(self, value: bool) -> None:
        if self._degraded == value:
            return
        self._degraded = value
        if self.bus is not None:
            self.bus.emit(
                Event(
                    type=EventType.HEALTH,
                    data={"component": "stt", "status": "degraded" if value else "ok"},
                )
            )

    async def prepare_early(self, *, trace: Any = None) -> None:
        """Optional hook called when the wake cue starts so `ws_open` overlaps the cue."""
        if self._prepared_early is not None:
            await self._prepared_early.close()
            self._prepared_early = None
        if self.cloud_ok() and hasattr(self.cloud, "open_early"):
            self._prepared_early = await self.cloud.open_early(trace=trace)

    async def transcribe(
        self,
        frames: asyncio.Queue,
        on_partial,
        preroll: list | None = None,
        *,
        no_speech_s: float | None = None,
        trace: Any = None,
    ) -> SttResult:
        """Capture an utterance locally first, replaying to cloud or offline Whisper on miss."""
        buf = UtteranceBuffer(max_s=self.cfg.timeouts.hard_cap_s)
        early = self._prepared_early
        self._prepared_early = None

        if early is None and self.cloud_ok() and hasattr(self.cloud, "open_early"):
            early = await self.cloud.open_early(trace=trace)

        if self._on_turn_active is not None:
            self._on_turn_active(True)
        try:
            decision, heard_speech, hit_cap = await self._capture(
                frames,
                buf,
                preroll=preroll,
                on_partial=on_partial,
                no_speech_s=no_speech_s,
                trace=trace,
            )
            if not heard_speech:
                if early is not None:
                    await early.close()
                return SttResult(None, "no_speech", source="local")

            if decision.accepted and decision.text:
                if early is not None:
                    await early.close()
                return SttResult(decision.text, "final", source="local")

            # Local miss: try cloud replay first if healthy
            if self.cloud is not None and (early is not None or self.cloud_ok()):
                if trace is not None:
                    trace.mark("replay_start")
                res = await self.cloud.replay_and_finish(
                    buf.frames,
                    frames,
                    on_partial,
                    early=early,
                    trailing_silence_ms=self.vad.hangover_ms,
                    pace_factor=self.pace_factor,
                    already_ended=True,
                    no_speech_s=no_speech_s,
                    trace=trace,
                )
                early = None  # consumed by replay_and_finish
                if trace is not None:
                    trace.mark("cloud_final")
                if res.reason != "error":
                    self._set_degraded(False)
                    return res
                # Cloud failed; check if breaker opened or fall through to offline recognizer
                self._set_degraded(True)
            else:
                if early is not None:
                    await early.close()
                    early = None
                self._set_degraded(True)

            # Offline fallback: local open recognizer (whisper)
            if self.open_local is not None:
                off = await self.open_local.transcribe_pcm(buf.pcm_bytes())
                if off.reason == "offline_unavailable":
                    return SttResult(None, "offline_unavailable", source="offline")
                return off
            return SttResult(
                None, "hard_cap" if hit_cap else "offline_unavailable", source="offline"
            )
        finally:
            if early is not None:
                with contextlib.suppress(BaseException):
                    await early.close()
            if self._on_turn_active is not None:
                self._on_turn_active(False)

    async def _capture(
        self,
        frames: asyncio.Queue,
        buf: UtteranceBuffer,
        *,
        preroll: list | None,
        on_partial,
        no_speech_s: float | None,
        trace: Any,
    ) -> tuple[LocalDecision, bool, bool]:
        """Run VAD + local closed-grammar recognizer frame-by-frame until speech_end or hard cap."""
        loop = asyncio.get_running_loop()
        self.vad.reset()
        self._agc.reset()
        session = self.local.start_session()
        wait_s = (
            self.cfg.timeouts.no_speech_s if no_speech_s is None else float(no_speech_s)
        )

        speech_started = False
        speech_ended = False
        last_partial = ""
        raw_peak = 0
        raw_frames: list[bytes] = []

        async def _process_frame(raw_frame: Any) -> None:
            nonlocal speech_started, speech_ended, last_partial, raw_peak
            pcm = _to_pcm_bytes(raw_frame)
            raw_frames.append(pcm)
            raw_arr = np.frombuffer(pcm, dtype=np.int16)
            if raw_arr.size:
                raw_peak = max(raw_peak, int(np.max(np.abs(raw_arr))))
            leveled = self._agc.process(pcm)
            buf.append(leveled)
            events = self.vad.feed(leveled)
            for ev in events:
                if ev.kind == "speech_start" and not speech_started:
                    speech_started = True
                    if trace is not None and "speech_start" not in trace.marks:
                        trace.mark("speech_start")
                elif ev.kind == "speech_end" and speech_started:
                    speech_ended = True
                    if trace is not None and "speech_end" not in trace.marks:
                        trace.mark("speech_end")
            partial = await loop.run_in_executor(
                local_stt_pool, session.accept_pcm, leveled
            )
            if partial and partial != last_partial and "[unk]" not in partial:
                last_partial = partial
                try:
                    on_partial(partial, source="local")
                except TypeError:
                    on_partial(partial)

        # Push-to-talk pre-roll frames first (if any)
        for pf in preroll or []:
            if buf.at_cap:
                break
            await _process_frame(pf)
            if speech_ended:
                break

        # Live frames until speech_end, no_speech timeout, or hard cap
        deadline_no_speech = loop.time() + wait_s
        while not speech_ended and not buf.at_cap:
            if not speech_started:
                rem = deadline_no_speech - loop.time()
                if rem <= 0:
                    break
                try:
                    frame = await asyncio.wait_for(frames.get(), timeout=rem)
                except TimeoutError:
                    break
            else:
                try:
                    frame = await asyncio.wait_for(
                        frames.get(), timeout=self.cfg.timeouts.hard_cap_s
                    )
                except TimeoutError:
                    break
            await _process_frame(frame)

        if not speech_started:
            return (
                LocalDecision(False, None, "", 0.0, "empty"),
                False,
                buf.at_cap,
            )

        text, words = await loop.run_in_executor(local_stt_pool, session.finalize)
        decision = await evaluate_local_result(
            text,
            words,
            confidence_floor=self.confidence_floor,
            tier1_matches=self.tier1_matches,
        )
        # Quiet desk/laptop mics (<-18 dBFS) can have soft word onset before causal AGC settles;
        # one fast (~30 ms) peak-normalized pass recovers short 1-word commands cleanly.
        if (
            not decision.accepted
            and decision.reason in ("empty", "low_confidence")
            and 0 < raw_peak < 4000
        ):
            arr = np.frombuffer(b"".join(raw_frames), dtype=np.int16)
            norm_pcm = (
                np.clip(arr.astype(np.float32) * (16000.0 / raw_peak), -32768, 32767)
                .astype(np.int16)
                .tobytes()
            )

            def _retry_decode() -> tuple[str, list]:
                s2 = self.local.start_session()
                s2.accept_pcm(norm_pcm)
                return s2.finalize()

            text2, words2 = await loop.run_in_executor(local_stt_pool, _retry_decode)
            decision2 = await evaluate_local_result(
                text2,
                words2,
                confidence_floor=self.confidence_floor,
                tier1_matches=self.tier1_matches,
            )
            if decision2.accepted:
                decision = decision2
        if trace is not None:
            trace.mark("local_final")
        return decision, True, buf.at_cap
