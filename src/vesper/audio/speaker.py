"""Local ONNX speaker verification (`SpeakerVerifier`) gated behind `features.speaker_verify`.

Layer:
    Audio / Biometric Security (Step 12.2 spike). Extracts Kaldi-compatible
    80-dim log-mel filterbank features (`extract_fbank`), computes L2-normalised
    speaker embeddings via ONNX Runtime (`ort_options()`), and verifies voice
    turns before destructive handlers when enabled in `Dispatcher`.

Boundaries:
    - Biometric privacy: stores ONLY the averaged L2-normalised embedding in
      a `0600` `.npz` file (`speaker.voiceprint_path`); never stores raw
      enrollment audio, never logs embeddings or PCM, and never sends
      biometric data off-device.
    - Anti-spoofing limitation: verifies vocal-tract similarity, NOT liveness;
      a playback recording is not stopped and this never replaces explicit
      destructive confirmation.

Feature flags:
    - Gated by `features.speaker_verify` (default `False` pending real-voice
      EER calibration on dev PC; ADR 0005).

Concurrency:
    - `verify_turn()` offloads CPU ONNX inference via `asyncio.to_thread` so
      it never blocks the daemon's `asyncio` event loop.

Invariants:
    - Uses `ort_options()` (`intra_op=1`, `inter_op=1`, spinning off) for
      zero idle CPU.
    - Fail-closed on voice turns when enabled: missing audio, audio shorter
      than `speaker.min_audio_s` (`1.0` s), or no enrolled voiceprint returns
      `False`. Typed turns bypass verification (`True`).

Failure modes:
    - Model-name mismatch between stored voiceprint and active ONNX model
      ignores the stale voiceprint (`reason="not_enrolled"`).

Side effects:
    - Reads/writes `0600` voiceprint `.npz` file on disk and loads the ONNX
      model on CPU.

References:
    - Phase 2 Guide v2.0.6 (§12.2), ADR 0005.
"""

from __future__ import annotations

import asyncio
import logging
import os
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..ort import ort_options

log = logging.getLogger(__name__)

DEFAULT_SAMPLE_RATE = 16000
_MEL_CACHE: dict[tuple[int, int, int, float, float], np.ndarray] = {}


def _hz_to_mel(hz: np.ndarray | float) -> np.ndarray | float:
    return 1127.0 * np.log(1.0 + np.asarray(hz, dtype=np.float64) / 700.0)


def _mel_to_hz(mel: np.ndarray | float) -> np.ndarray | float:
    return 700.0 * (np.exp(np.asarray(mel, dtype=np.float64) / 1127.0) - 1.0)


def _mel_filterbank(
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    n_fft: int = 512,
    n_mels: int = 80,
    low_freq: float = 20.0,
    high_freq: float = 7600.0,
) -> np.ndarray:
    key = (sample_rate, n_fft, n_mels, low_freq, high_freq)
    cached = _MEL_CACHE.get(key)
    if cached is not None:
        return cached
    nyq = sample_rate / 2.0
    hi = min(high_freq, nyq)
    mel_pts = np.linspace(_hz_to_mel(low_freq), _hz_to_mel(hi), n_mels + 2)
    hz_pts = _mel_to_hz(mel_pts)
    fft_freqs = np.linspace(0.0, nyq, n_fft // 2 + 1)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(n_mels):
        f_left, f_center, f_right = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        if f_center > f_left:
            up = (fft_freqs - f_left) / (f_center - f_left)
        else:
            up = np.zeros_like(fft_freqs)
        if f_right > f_center:
            down = (f_right - fft_freqs) / (f_right - f_center)
        else:
            down = np.zeros_like(fft_freqs)
        fb[m] = np.maximum(0.0, np.minimum(up, down)).astype(np.float32)
    _MEL_CACHE[key] = fb
    return fb


def extract_fbank(
    pcm: np.ndarray,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    n_mels: int = 80,
    normalize_samples: bool = True,
    apply_cmn: bool = True,
) -> np.ndarray:
    """Compute Kaldi-compatible 80-dim log-mel filterbank features with shape (T, 80)."""
    wav = np.asarray(pcm)
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    if wav.dtype == np.int16:
        sig = wav.astype(np.float32)
        if normalize_samples:
            sig = sig / 32768.0
    else:
        sig = wav.astype(np.float32)
        if not normalize_samples and np.max(np.abs(sig), initial=0.0) <= 1.5:
            sig = sig * 32768.0
        elif normalize_samples and np.max(np.abs(sig), initial=0.0) > 1.5:
            sig = sig / 32768.0

    frame_len = round(0.025 * sample_rate)  # 400 samples @ 16 kHz
    frame_shift = round(0.010 * sample_rate)  # 160 samples @ 16 kHz
    n_fft = 1
    while n_fft < frame_len:
        n_fft <<= 1

    if sig.size < frame_len:
        sig = np.pad(sig, (0, frame_len - sig.size))

    n_frames = 1 + (sig.size - frame_len) // frame_shift
    idx = (
        np.arange(frame_len, dtype=np.int64)[None, :]
        + np.arange(n_frames, dtype=np.int64)[:, None] * frame_shift
    )
    frames = sig[idx].copy()
    # Remove per-frame DC offset and apply 0.97 pre-emphasis (Kaldi default)
    frames -= frames.mean(axis=1, keepdims=True)
    frames[:, 1:] = frames[:, 1:] - 0.97 * frames[:, :-1]
    frames[:, 0] *= 0.03

    # Povey window (Hann^0.85)
    n = np.arange(frame_len, dtype=np.float32)
    window = np.power(0.5 - 0.5 * np.cos(2.0 * np.pi * n / (frame_len - 1)), 0.85)
    frames *= window[None, :]

    spec = np.fft.rfft(frames, n=n_fft, axis=1)
    power = (spec.real**2 + spec.imag**2).astype(np.float32)
    fb = _mel_filterbank(sample_rate=sample_rate, n_fft=n_fft, n_mels=n_mels)
    mel_energy = np.maximum(power @ fb.T, np.float32(1e-10))
    feats = np.log(mel_energy).astype(np.float32)
    if apply_cmn:
        feats = feats - feats.mean(axis=0, keepdims=True)
    return feats


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(v))
    if norm <= 1e-12:
        return v
    return (v / norm).astype(np.float32)


def delete_voiceprint(path: Path) -> bool:
    """Delete the stored local voiceprint file if it exists."""
    p = Path(path).expanduser()
    if p.exists():
        p.unlink()
        return True
    return False


@dataclass(frozen=True)
class VerifyResult:
    """Outcome of `SpeakerVerifier.verify_pcm()` (`reason`: `"ok"`, `"below_threshold"`, `"not_enrolled"`, `"audio_too_short"`)."""

    ok: bool
    score: float
    threshold: float
    reason: str = "ok"


class SpeakerVerifier:
    """ONNX speaker-embedding verifier using single-threaded ort_options()."""

    def __init__(
        self,
        model_path: str | Path,
        voiceprint_path: str | Path,
        *,
        threshold: float = 0.55,
        min_audio_s: float = 1.0,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
    ) -> None:
        """Load the speaker-embedding ONNX model using `ort_options()` (`min_audio_s` in seconds)."""
        self.model_path = Path(model_path).expanduser()
        self.voiceprint_path = Path(voiceprint_path).expanduser()
        self.threshold = float(threshold)
        self.min_audio_s = float(min_audio_s)
        self.sample_rate = int(sample_rate)

        import onnxruntime as ort

        self._ort_session = ort.InferenceSession(
            str(self.model_path),
            sess_options=ort_options(),
            providers=["CPUExecutionProvider"],
        )
        self._input_name = self._ort_session.get_inputs()[0].name
        self._output_name = self._ort_session.get_outputs()[0].name
        meta = self._ort_session.get_modelmeta().custom_metadata_map or {}
        self.model_name = self.model_path.name
        self.normalize_samples = meta.get("normalize_samples", "1") != "0"
        self.output_dim = int(
            meta.get("output_dim") or self._ort_session.get_outputs()[0].shape[-1]
        )

    def embed(self, pcm: np.ndarray) -> np.ndarray:
        """Compute an L2-normalized speaker embedding from 16 kHz mono PCM."""
        feats = extract_fbank(
            pcm,
            sample_rate=self.sample_rate,
            normalize_samples=self.normalize_samples,
            apply_cmn=True,
        )
        inp = feats[None, :, :].astype(np.float32)
        out = self._ort_session.run([self._output_name], {self._input_name: inp})[0]
        return _l2_normalize(out[0])

    def enroll(self, clips: Sequence[np.ndarray]) -> Path:
        """Average and L2-normalize embeddings from enrollment clips; write 0600 voiceprint."""
        if not clips:
            raise ValueError("at least one audio clip is required for enrollment")
        embs = [self.embed(c) for c in clips]
        avg = _l2_normalize(np.mean(np.stack(embs, axis=0), axis=0))

        target = self.voiceprint_path
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=".voiceprint-", suffix=".npz", dir=str(target.parent)
        )
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            os.chmod(tmp_path, 0o600)
            with open(tmp_path, "wb") as fh:
                np.savez(
                    fh,
                    embedding=avg,
                    model_name=np.array(self.model_name),
                    num_clips=np.array(len(embs), dtype=np.int32),
                )
            os.chmod(tmp_path, 0o600)
            os.replace(tmp_path, target)
            os.chmod(target, 0o600)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
        log.info(
            "speaker voiceprint enrolled",
            extra={"data": {"model": self.model_name, "clips": len(embs)}},
        )
        return target

    def load_voiceprint(self) -> np.ndarray | None:
        """Load the stored L2-normalised voiceprint embedding, or `None` if absent or mismatched."""
        if not self.voiceprint_path.exists():
            return None
        with np.load(self.voiceprint_path, allow_pickle=False) as data:
            saved_model = str(data["model_name"].item()) if "model_name" in data else ""
            if saved_model and saved_model != self.model_name:
                log.warning(
                    "voiceprint model mismatch; ignoring stored voiceprint",
                    extra={"data": {"saved": saved_model, "active": self.model_name}},
                )
                return None
            return _l2_normalize(data["embedding"])

    def verify_pcm(self, pcm: np.ndarray) -> VerifyResult:
        """Score 16 kHz mono `pcm` against the enrolled voiceprint via cosine similarity."""
        arr = np.asarray(pcm)
        if arr.size < int(self.min_audio_s * self.sample_rate):
            return VerifyResult(False, 0.0, self.threshold, reason="audio_too_short")
        vp = self.load_voiceprint()
        if vp is None:
            return VerifyResult(False, 0.0, self.threshold, reason="not_enrolled")
        emb = self.embed(arr)
        score = float(np.dot(emb, vp))
        ok = score >= self.threshold
        return VerifyResult(
            ok=ok,
            score=score,
            threshold=self.threshold,
            reason="ok" if ok else "below_threshold",
        )

    async def verify_turn(self, turn: Any) -> bool:
        """Dispatcher hook: verify speaker on voice turns without blocking the event loop."""
        if getattr(turn, "source", "typed") != "voice":
            return True
        pcm = getattr(turn, "audio_pcm", None)
        if pcm is None:
            log.info(
                "speaker verification refused: missing audio",
                extra={"data": {"turn_id": getattr(turn, "id", "")}},
            )
            return False
        res = await asyncio.to_thread(self.verify_pcm, pcm)
        log.info(
            "speaker verification completed",
            extra={
                "data": {
                    "turn_id": getattr(turn, "id", ""),
                    "ok": res.ok,
                    "score": round(res.score, 3),
                    "reason": res.reason,
                }
            },
        )
        return res.ok
