"""Sarvam AI realtime streaming STT client with early open, replay, and keepalive pings.

Layer:
    STT / Cloud. Opens one translate-mode realtime WebSocket per utterance
    (`saaras:v4`, `language_code="auto"`, `encoding="linear16"`, 16 kHz),
    wrapped by `CircuitBreaker` (`3` failures -> `60` s cool-off).

Boundaries:
    - Cloud STT transport only; API key is fetched via `get_secret("sarvam")`.

Feature flags:
    - Default STT backend when `features.local_stt` is `False`; serves as the
      cloud replay backend under `HybridStt` when `features.local_stt` is `True`.

Concurrency:
    - Async-only on the daemon's `asyncio` event loop. Spawns three sibling
      tasks (`sender`, 5 s `pinger`, `receiver`) and always cancels and
      gathers all three together in `finally` so no orphan tasks leak.

Invariants:
    - Sends a `RealtimePing` every 5 s to prevent Sarvam's 60 s idle close
      (code 1008).
    - Respects `timeouts.no_speech_s` (8 s), `timeouts.follow_up_s` (15 s when
      passed via `no_speech_s`), and `timeouts.hard_cap_s` (30 s).
    - Performs at most one reconnect-and-replay if the socket drops
      mid-utterance while below `hard_cap_s`.

Failure modes:
    - Exceptions increment `CircuitBreaker` and return
      `SttResult(None, "error", source="cloud")`.

Side effects:
    - Opens outbound WSS connections to Sarvam AI and reads the `"sarvam"`
      secret from env/keyring.

References:
    - Design v2.0.6 (STT), Phase 2 Guide v2.0.6 (§10.3).
"""

import array
import asyncio
import base64
import contextlib
import logging
from collections.abc import Sequence
from typing import Any

from sarvamai import AsyncSarvamAI
from sarvamai.types import (
    RealtimeAudioInput,
    RealtimeEnd,
    RealtimePing,
)

from vesper.config import Config

from ..secrets import get_secret
from .base import SttResult
from .breaker import CircuitBreaker

log = logging.getLogger(__name__)

FRAME_MS = 80.0
FRAME_SAMPLES = 1280
SILENCE_FRAME = bytes(FRAME_SAMPLES * 2)  # 80 ms of 16 kHz int16 silence


def _to_pcm_bytes(frame: bytes | bytearray | memoryview | Sequence[int]) -> bytes:
    if isinstance(frame, (bytes, bytearray, memoryview)):
        return bytes(frame)
    return array.array("h", frame).tobytes()


def b64(pcm: bytes | bytearray | memoryview | Sequence[int]) -> str:
    """Base64-encode a 16 kHz int16 PCM frame for Sarvam `RealtimeAudioInput`."""
    return base64.b64encode(_to_pcm_bytes(pcm)).decode("utf-8")


class EarlyCloudSession:
    """An already-opened Sarvam WebSocket kept alive with 5 s pings and zero audio sent."""

    def __init__(self, cm: Any, ws: Any, pinger: asyncio.Task[None]) -> None:
        """Wrap an entered WebSocket context manager and its 5 s keepalive `pinger` task."""
        self._cm = cm
        self.ws = ws
        self.pinger = pinger
        self._closed = False

    async def close(self) -> None:
        """Idempotently cancel the keepalive pinger and close the WebSocket."""
        if self._closed:
            return
        self._closed = True
        self.pinger.cancel()
        with contextlib.suppress(BaseException):
            await self.pinger
        with contextlib.suppress(BaseException):
            await self._cm.__aexit__(None, None, None)


class SarvamStt:
    """Realtime streaming Sarvam AI `Stt` client with circuit breaker and replay support."""

    def __init__(
        self,
        cfg: Config,
        breaker: CircuitBreaker | None = None,
        *,
        client: Any = None,
    ):
        """Initialise the Sarvam client (reading `"sarvam"` secret unless `client` is injected)."""
        self.cfg = cfg
        self.client = (
            client
            if client is not None
            else AsyncSarvamAI(api_subscription_key=get_secret("sarvam"))
        )
        self.breaker = breaker or CircuitBreaker(failures=3, cool_off_s=60)

    def _open(self):
        return self.client.speech_to_text_realtime_streaming.connect(
            language_code="auto",
            model="saaras:v4",
            mode="translate",
            encoding="linear16",
            sample_rate=16000,
            silence_duration_ms=500,
        )

    async def open_early(self, *, trace: Any = None) -> EarlyCloudSession | None:
        """Open the WebSocket early (e.g. during wake cue) with 5 s pings and zero audio sent."""
        if not self.breaker.allow():
            return None
        cm = self._open()
        try:
            ws = await cm.__aenter__()
        except asyncio.CancelledError:
            raise
        except Exception:
            self.breaker.record_failure()
            log.warning("early Sarvam socket open failed", exc_info=True)
            return None
        if trace is not None:
            trace.mark("ws_open")
        pinger = asyncio.create_task(self._pinger(ws))
        return EarlyCloudSession(cm, ws, pinger)

    async def transcribe(
        self,
        frames,
        on_partial,
        preroll=None,
        *,
        no_speech_s: float | None = None,
        trace=None,
    ) -> SttResult:
        """Stream live frames directly to Sarvam with one reconnect-and-replay on mid-utterance drop."""
        if not self.breaker.allow():
            return SttResult(None, "error", source="cloud")

        sent_buf: list[bytes] = [_to_pcm_bytes(f) for f in (preroll or [])]
        max_frames = max(1, int((self.cfg.timeouts.hard_cap_s * 1000.0) / FRAME_MS))

        for attempt in range(2):
            spoken = asyncio.Event()
            try:
                async with self._open() as ws:
                    if trace is not None and attempt == 0:
                        trace.mark("ws_open")
                    sender = asyncio.create_task(
                        self._stream_sender(
                            ws,
                            frames,
                            sent_buf,
                            replay_existing=(attempt > 0 or bool(sent_buf)),
                            max_frames=max_frames,
                        )
                    )
                    pinger = asyncio.create_task(self._pinger(ws))
                    receiver = asyncio.create_task(
                        self._receiver(ws, on_partial, spoken, trace=trace)
                    )
                    tasks = [sender, pinger, receiver]
                    try:
                        return await self._wait(
                            tasks, receiver, spoken, no_speech_s=no_speech_s
                        )
                    finally:
                        for t in tasks:
                            t.cancel()
                        await asyncio.gather(*tasks, return_exceptions=True)
            except asyncio.CancelledError:
                raise
            except Exception:
                self.breaker.record_failure()
                can_retry = (
                    attempt == 0
                    and spoken.is_set()
                    and len(sent_buf) > 0
                    and len(sent_buf) < max_frames
                    and self.breaker.allow()
                )
                if can_retry:
                    log.warning(
                        "stt socket dropped mid-utterance; reconnecting & replaying"
                    )
                    continue
                log.exception("stt failed")
                return SttResult(None, "error", source="cloud")
        return SttResult(None, "error", source="cloud")

    async def replay_and_finish(
        self,
        buffered_frames: list[bytes],
        frames: asyncio.Queue | None,
        on_partial,
        *,
        early: EarlyCloudSession | None = None,
        trailing_silence_ms: float = 300.0,
        pace_factor: float = 0.0,
        already_ended: bool = True,
        no_speech_s: float | None = None,
        trace=None,
    ) -> SttResult:
        """Replay buffered post-drain frames to Sarvam (burst or paced) with one reconnect-and-replay."""
        if early is None and not self.breaker.allow():
            return SttResult(None, "error", source="cloud")

        sent_buf: list[bytes] = [_to_pcm_bytes(f) for f in buffered_frames]
        max_frames = max(1, int((self.cfg.timeouts.hard_cap_s * 1000.0) / FRAME_MS))
        silence_frames = max(1, int((trailing_silence_ms + FRAME_MS - 1) // FRAME_MS))

        for attempt in range(2):
            spoken = asyncio.Event()
            use_early = early if attempt == 0 else None
            early = None
            cm = None
            ws = None
            pinger = None
            try:
                if use_early is not None:
                    ws = use_early.ws
                    pinger = use_early.pinger
                else:
                    cm = self._open()
                    ws = await cm.__aenter__()
                    if trace is not None and "ws_open" not in trace.marks:
                        trace.mark("ws_open")
                    pinger = asyncio.create_task(self._pinger(ws))

                sender = asyncio.create_task(
                    self._replay_sender(
                        ws,
                        sent_buf,
                        frames if not already_ended else None,
                        silence_frames=silence_frames if already_ended else 0,
                        pace_factor=pace_factor,
                        max_frames=max_frames,
                    )
                )
                receiver = asyncio.create_task(
                    self._receiver(ws, on_partial, spoken, trace=trace)
                )
                tasks = [sender, pinger, receiver]
                try:
                    return await self._wait(
                        tasks,
                        receiver,
                        spoken,
                        no_speech_s=no_speech_s,
                        already_spoken=bool(sent_buf),
                        final_cap_s=(
                            min(
                                self.cfg.timeouts.hard_cap_s,
                                self.cfg.timeouts.no_speech_s
                                if no_speech_s is None
                                else no_speech_s,
                            )
                            if already_ended
                            else None
                        ),
                    )
                finally:
                    for t in tasks:
                        t.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
            except asyncio.CancelledError:
                raise
            except Exception:
                self.breaker.record_failure()
                can_retry = (
                    attempt == 0
                    and len(sent_buf) > 0
                    and len(sent_buf) <= max_frames
                    and self.breaker.allow()
                )
                if can_retry:
                    log.warning(
                        "stt replay socket dropped; reconnecting once and replaying %d frames",
                        len(sent_buf),
                    )
                    continue
                log.exception("stt replay failed")
                return SttResult(None, "error", source="cloud")
            finally:
                if use_early is not None:
                    await use_early.close()
                elif cm is not None:
                    with contextlib.suppress(BaseException):
                        await cm.__aexit__(None, None, None)

        return SttResult(None, "error", source="cloud")

    async def _wait(
        self,
        tasks: list[asyncio.Task],
        receiver,
        spoken: asyncio.Event,
        *,
        no_speech_s: float | None = None,
        already_spoken: bool = False,
        final_cap_s: float | None = None,
    ) -> SttResult:
        t = self.cfg.timeouts
        wait_s = t.no_speech_s if no_speech_s is None else no_speech_s
        if not already_spoken:
            spoke = asyncio.create_task(spoken.wait())
            try:
                if not await self._race({spoke, receiver}, tasks, wait_s):
                    return SttResult(None, "no_speech", source="cloud")
            finally:
                spoke.cancel()
        cap_s = t.hard_cap_s if final_cap_s is None else final_cap_s
        if not receiver.done() and not await self._race({receiver}, tasks, cap_s):
            return SttResult(
                None,
                "no_speech" if final_cap_s is not None else "hard_cap",
                source="cloud",
            )
        text = receiver.result()
        self.breaker.record_success()
        return SttResult(text, "final" if text else "no_speech", source="cloud")

    async def _race(
        self, goals: set, tasks: list[asyncio.Task], timeout: float
    ) -> bool:
        done, _ = await asyncio.wait(
            {*goals, *tasks}, timeout=timeout, return_when=asyncio.FIRST_COMPLETED
        )
        for d in done:
            if not d.cancelled() and d.exception() is not None:
                raise d.exception()
        return bool(done & goals)

    async def _stream_sender(
        self,
        ws,
        frames,
        sent_buf: list[bytes],
        *,
        replay_existing: bool,
        max_frames: int,
    ):
        if replay_existing:
            for pcm in list(sent_buf):
                await ws.send_realtime_audio_input(RealtimeAudioInput(audio=b64(pcm)))
        while len(sent_buf) < max_frames:
            pcm = _to_pcm_bytes(await frames.get())
            await ws.send_realtime_audio_input(RealtimeAudioInput(audio=b64(pcm)))
            sent_buf.append(pcm)
        await asyncio.Future()

    async def _replay_sender(
        self,
        ws,
        sent_buf: list[bytes],
        frames: asyncio.Queue | None,
        *,
        silence_frames: int,
        pace_factor: float,
        max_frames: int,
    ):
        delay_s = (FRAME_MS / 1000.0) / pace_factor if pace_factor > 0 else 0.0
        for pcm in list(sent_buf):
            await ws.send_realtime_audio_input(RealtimeAudioInput(audio=b64(pcm)))
            if delay_s > 0:
                await asyncio.sleep(delay_s)
        if frames is not None:
            while len(sent_buf) < max_frames:
                pcm = _to_pcm_bytes(await frames.get())
                sent_buf.append(pcm)
                await ws.send_realtime_audio_input(RealtimeAudioInput(audio=b64(pcm)))
        for _ in range(silence_frames):
            await ws.send_realtime_audio_input(
                RealtimeAudioInput(audio=b64(SILENCE_FRAME))
            )
            if delay_s > 0:
                await asyncio.sleep(delay_s)
        if frames is None and hasattr(ws, "send_realtime_end"):
            await ws.send_realtime_end(RealtimeEnd())
        # Keep sender alive until receiver finishes so _race does not exit early.
        await asyncio.Future()

    async def _pinger(self, ws):
        while True:
            await asyncio.sleep(5)
            await ws.send_realtime_ping(RealtimePing())

    async def _receiver(self, ws, on_partial, spoken: asyncio.Event, *, trace=None):
        async for ev in ws:
            if ev.event == "vad.speech_start":
                if trace is not None and "speech_start" not in trace.marks:
                    trace.mark("speech_start")
                spoken.set()
            elif ev.event == "vad.speech_end":
                if trace is not None and "speech_end" not in trace.marks:
                    trace.mark("speech_end")
            elif ev.event == "transcript.partial":
                try:
                    on_partial(ev.text, source="cloud")
                except TypeError:
                    on_partial(ev.text)
            elif ev.event == "transcript.final":
                return ev.text
        return None
