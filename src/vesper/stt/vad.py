"""Voice Activity Detection (`WebRtcVad`, `SileroVad`, `EnergyVad`) for 80 ms 16 kHz frames.

Layer:
    STT / VAD. Detects debounced `speech_start` and `speech_end` transitions
    with configurable `hangover_ms` (default `300.0` ms, configured via
    `stt.hangover_ms`) for `HybridStt` and `CommandSession`.

Boundaries:
    - Frame-level speech endpointing only; performs no transcription or audio
      capture.

Feature flags:
    - Selected via `stt.vad` (`"silero"` or `"webrtc"`) when
      `features.local_stt` is enabled.

Concurrency:
    - Synchronous `feed()` called per 80 ms frame on the `asyncio` event loop
      (<0.35 ms p95 for Silero, <0.02 ms p95 for WebRTC; ADR 0006 Part 2).

Invariants:
    - `SileroVad` uses `ort_options()` (single thread, spinning off) and
      auto-detects Silero v4 (`h`/`c`) vs v5 (`state` + 64-sample context).
    - Always call `reset()` between utterances.

Failure modes:
    - `SileroVad` raises `FileNotFoundError` if `model_path` is missing.

Side effects:
    - `SileroVad` loads the ONNX model file on CPU.

References:
    - Phase 2 Guide v2.0.6 (§10.1), ADR 0006 (Part 2).
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

import numpy as np

from ..ort import ort_options

SAMPLE_RATE = 16000


@dataclass(frozen=True)
class VadEvent:
    """Speech boundary event (`speech_start` or `speech_end`) with cumulative sample offset."""

    kind: Literal["speech_start", "speech_end"]
    sample_offset: int = 0


class Vad(Protocol):
    """Protocol for stateful 16 kHz PCM Voice Activity Detectors."""

    hangover_ms: float

    def feed(self, frame: np.ndarray) -> list[VadEvent]:
        """Process one int16 PCM frame (typically 80 ms / 1280 samples) and emit VAD events."""
        ...

    def reset(self) -> None:
        """Reset internal buffers and hysteresis state before a new utterance."""
        ...


def _to_int16_1d(frame: np.ndarray | bytes | bytearray | memoryview) -> np.ndarray:
    if isinstance(frame, (bytes, bytearray, memoryview)):
        return np.frombuffer(frame, dtype=np.int16)
    arr = np.asarray(frame, dtype=np.int16)
    return arr.reshape(-1)


class CausalSoftAgc:
    """Zero-lookahead causal soft-AGC for quiet desk/laptop microphones.

    Tracks a smoothed background noise floor and boosts active speech toward
    `target_rms` (capped at `max_gain`, peak-limited to `<= 28000` so int16
    never clips). Already-loud microphones (`rms >= target_rms`) pass through
    at `1.0x` gain untouched.
    """

    def __init__(
        self,
        *,
        target_rms: float = 3000.0,
        max_gain: float = 20.0,
        min_active_rms: float = 15.0,
    ) -> None:
        """Initialise causal soft-AGC with target RMS, max linear gain, and minimum RMS gate."""
        self.target_rms = float(target_rms)
        self.max_gain = float(max_gain)
        self.min_active_rms = float(min_active_rms)
        self.reset()

    def reset(self) -> None:
        """Reset gain and noise-floor tracker at the start of each utterance."""
        self._gain = 1.0
        self._noise_rms = 0.0
        self._frames = 0

    def process(self, pcm_bytes: bytes) -> bytes:
        """Return gain-leveled 16 kHz mono int16 PCM bytes for one frame."""
        arr = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32)
        if arr.size == 0:
            return pcm_bytes
        rms = float(np.sqrt(np.mean(arr * arr)))
        peak = float(np.max(np.abs(arr)))
        self._frames += 1

        if self._frames == 1:
            self._noise_rms = rms
        elif rms < self._noise_rms * 1.5 + 10.0:
            self._noise_rms = 0.9 * self._noise_rms + 0.1 * rms

        speech_thresh = max(self.min_active_rms, self._noise_rms * 2.2)
        if rms >= speech_thresh:
            desired = min(self.max_gain, max(1.0, self.target_rms / max(rms, 1.0)))
            alpha = 0.75 if desired > self._gain else 0.35
            self._gain = (1.0 - alpha) * self._gain + alpha * desired

        eff_gain = self._gain
        if peak * eff_gain > 28000.0 and peak > 0.0:
            eff_gain = min(eff_gain, 28000.0 / peak)
            self._gain = min(self._gain, eff_gain)

        if eff_gain <= 1.01:
            return pcm_bytes
        scaled = np.clip(np.round(arr * eff_gain), -32768, 32767).astype(np.int16)
        return scaled.tobytes()


class _VadHysteresis:
    """Turns per-chunk speech booleans into debounced `speech_start` / `speech_end` events."""

    def __init__(
        self,
        *,
        hangover_ms: float = 300.0,
        min_speech_ms: float = 80.0,
    ) -> None:
        self.hangover_ms = float(hangover_ms)
        self.min_speech_ms = float(min_speech_ms)
        self.reset()

    def reset(self) -> None:
        self.in_speech = False
        self._speech_ms = 0.0
        self._silence_ms = 0.0
        self._samples_seen = 0

    def step(self, is_speech: bool, chunk_samples: int) -> VadEvent | None:
        chunk_ms = (chunk_samples / SAMPLE_RATE) * 1000.0
        self._samples_seen += chunk_samples
        if not self.in_speech:
            if is_speech:
                self._speech_ms += chunk_ms
                if self._speech_ms >= self.min_speech_ms:
                    self.in_speech = True
                    self._silence_ms = 0.0
                    return VadEvent("speech_start", sample_offset=self._samples_seen)
            else:
                self._speech_ms = 0.0
            return None

        if is_speech:
            self._silence_ms = 0.0
            return None

        self._silence_ms += chunk_ms
        if self._silence_ms >= self.hangover_ms:
            self.in_speech = False
            self._speech_ms = 0.0
            self._silence_ms = 0.0
            return VadEvent("speech_end", sample_offset=self._samples_seen)
        return None


class WebRtcVad:
    """WebRTC VAD splitting each 80 ms (1280-sample) frame into four 20 ms (320-sample) pieces."""

    def __init__(
        self,
        *,
        aggressiveness: int = 2,
        hangover_ms: float = 300.0,
        min_speech_ms: float = 80.0,
    ) -> None:
        """Initialise WebRTC VAD with `aggressiveness` (`0`–`3`) and hysteresis (ms)."""
        import webrtcvad

        self._vad = webrtcvad.Vad(aggressiveness)
        self.hangover_ms = float(hangover_ms)
        self._hyst = _VadHysteresis(
            hangover_ms=hangover_ms, min_speech_ms=min_speech_ms
        )
        self._buf = np.zeros(0, dtype=np.int16)

    def reset(self) -> None:
        """Clear residual PCM buffer and hysteresis state."""
        self._hyst.reset()
        self._buf = np.zeros(0, dtype=np.int16)

    def feed(self, frame: np.ndarray) -> list[VadEvent]:
        """Feed int16 PCM samples and return any `speech_start`/`speech_end` events."""
        pcm = _to_int16_1d(frame)
        if pcm.size == 0:
            return []
        self._buf = np.concatenate((self._buf, pcm)) if self._buf.size else pcm
        events: list[VadEvent] = []
        chunk_len = 320  # 20 ms at 16 kHz
        pos = 0
        while pos + chunk_len <= self._buf.size:
            piece = self._buf[pos : pos + chunk_len]
            pos += chunk_len
            speaking = bool(self._vad.is_speech(piece.tobytes(), SAMPLE_RATE))
            ev = self._hyst.step(speaking, chunk_len)
            if ev is not None:
                events.append(ev)
        self._buf = self._buf[pos:]
        return events


class SileroVad:
    """Silero ONNX VAD buffering 80 ms frames into 32 ms (512-sample) 16 kHz chunks."""

    def __init__(
        self,
        model_path: Path | str,
        *,
        threshold: float = 0.4,
        hangover_ms: float = 300.0,
        min_speech_ms: float = 96.0,
    ) -> None:
        """Load Silero VAD ONNX model from `model_path` using `ort_options()`.

        Raises:
            FileNotFoundError: If `model_path` does not exist.
        """
        from onnxruntime import InferenceSession

        p = Path(model_path).expanduser()
        if not p.exists():
            raise FileNotFoundError(f"Silero VAD model not found: {p}")
        self._ort_session = InferenceSession(
            str(p), sess_options=ort_options(), providers=["CPUExecutionProvider"]
        )
        self._input_names = {i.name for i in self._ort_session.get_inputs()}
        self._is_v5 = "state" in self._input_names
        self.threshold = float(threshold)
        self.hangover_ms = float(hangover_ms)
        self._hyst = _VadHysteresis(
            hangover_ms=hangover_ms, min_speech_ms=min_speech_ms
        )
        self._sr = np.array(SAMPLE_RATE, dtype=np.int64)
        self.reset()

    def reset(self) -> None:
        """Zero Silero RNN state, context window, and hysteresis counters."""
        self._hyst.reset()
        self._buf = np.zeros(0, dtype=np.float32)
        self._context = np.zeros((1, 64), dtype=np.float32)
        if self._is_v5:
            self._state = np.zeros((2, 1, 128), dtype=np.float32)
        else:
            self._h = np.zeros((2, 1, 64), dtype=np.float32)
            self._c = np.zeros((2, 1, 64), dtype=np.float32)

    def _prob(self, chunk_f32: np.ndarray) -> float:
        x = chunk_f32.reshape(1, 512)
        if self._is_v5:
            inp = np.concatenate((self._context, x), axis=1)
            out, self._state = self._ort_session.run(
                None, {"input": inp, "state": self._state, "sr": self._sr}
            )
            self._context = x[:, -64:]
            return float(np.asarray(out).reshape(-1)[0])
        out, self._h, self._c = self._ort_session.run(
            None, {"input": x, "h": self._h, "c": self._c, "sr": self._sr}
        )
        return float(np.asarray(out).reshape(-1)[0])

    def feed(self, frame: np.ndarray) -> list[VadEvent]:
        """Feed int16 PCM samples in 512-sample (32 ms) chunks and return VAD events."""
        pcm = _to_int16_1d(frame)
        if pcm.size == 0:
            return []
        f32 = pcm.astype(np.float32) / 32768.0
        self._buf = np.concatenate((self._buf, f32)) if self._buf.size else f32
        events: list[VadEvent] = []
        chunk_len = 512  # 32 ms at 16 kHz
        pos = 0
        while pos + chunk_len <= self._buf.size:
            piece = self._buf[pos : pos + chunk_len]
            pos += chunk_len
            prob = self._prob(piece)
            ev = self._hyst.step(prob >= self.threshold, chunk_len)
            if ev is not None:
                events.append(ev)
        self._buf = self._buf[pos:]
        return events


class EnergyVad:
    """Lightweight RMS-energy VAD useful for deterministic tests without external binaries."""

    def __init__(
        self,
        *,
        rms_threshold: float = 500.0,
        hangover_ms: float = 300.0,
        min_speech_ms: float = 80.0,
    ) -> None:
        """Initialise RMS-energy VAD with `rms_threshold` and hysteresis timings (ms)."""
        self.rms_threshold = float(rms_threshold)
        self.hangover_ms = float(hangover_ms)
        self._hyst = _VadHysteresis(
            hangover_ms=hangover_ms, min_speech_ms=min_speech_ms
        )

    def reset(self) -> None:
        """Reset hysteresis state."""
        self._hyst.reset()

    def feed(self, frame: np.ndarray) -> list[VadEvent]:
        """Compute frame RMS and emit any `speech_start`/`speech_end` event."""
        pcm = _to_int16_1d(frame)
        if pcm.size == 0:
            return []
        rms = float(np.sqrt(np.mean(pcm.astype(np.float32) ** 2)))
        ev = self._hyst.step(rms >= self.rms_threshold, pcm.size)
        return [ev] if ev is not None else []
