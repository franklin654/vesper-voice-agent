"""Wake chime and command-session tick WAV generation and async playback.

Layer:
    Audio / Feedback. Synthesises gentle faded sine-wave WAV cues
    (`generate_cue_wav`, `generate_tick_wav`) and plays them asynchronously
    via `pw-play`, `paplay`, or `aplay` (`Cue`).

Boundaries:
    - Audio playback only; callers must `drain()` the audio queue after
      `Cue.play()` finishes so the chime is never fed to STT.

Feature flags:
    - Configured via `wakeword.cue_wav` and `wakeword.tick_wav`.

Concurrency:
    - `Cue.play()` awaits a subprocess on the daemon's `asyncio` event loop
      with `timeout_s` (default `2.0` s) and kills the player on timeout.

Invariants:
    - Generated WAVs are 16 kHz mono int16 PCM.

Failure modes:
    - Missing audio player binary or missing WAV file is a silent no-op.

Side effects:
    - Writes WAV files on generation; spawns `pw-play`/`paplay`/`aplay` on
      playback.

References:
    - Design v2.0.6 (Audio pipeline), Phase 2 Guide v2.0.6 (§11).
"""

import asyncio
import math
import shutil
import struct
import wave
from pathlib import Path


def generate_cue_wav(
    path: Path,
    duration_s: float = 0.25,
    freq_hz: float = 880.0,
    sample_rate: int = 16000,
    amplitude: float = 0.25,
) -> Path:
    """Write a short, gentle faded sine chime WAV (16 kHz mono int16) if missing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    n_samples = int(sample_rate * duration_s)
    fade_in = max(1, int(sample_rate * 0.01))
    fade_out = max(1, int(sample_rate * 0.10))
    frames = bytearray()
    for i in range(n_samples):
        env = 1.0
        if i < fade_in:
            env = i / fade_in
        elif i >= n_samples - fade_out:
            env = (n_samples - 1 - i) / fade_out
        sample = int(
            32767
            * amplitude
            * env
            * math.sin(2.0 * math.pi * freq_hz * i / sample_rate)
        )
        frames.extend(struct.pack("<h", max(-32768, min(32767, sample))))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(frames))
    return path


def generate_tick_wav(path: Path) -> Path:
    """Write a short 60 ms tick WAV used between commands in COMMAND_SESSION."""
    return generate_cue_wav(
        path,
        duration_s=0.06,
        freq_hz=1200.0,
        amplitude=0.18,
    )


class Cue:
    """Plays a short wake chime and waits for it to finish before audio is drained."""

    def __init__(self, wav_path: Path | str, timeout_s: float = 2.0):
        """Initialise the player for `wav_path` with a playback `timeout_s` (seconds)."""
        self.wav_path = Path(wav_path)
        self.timeout_s = timeout_s
        self.player = (
            shutil.which("pw-play") or shutil.which("paplay") or shutil.which("aplay")
        )

    async def play(self) -> None:
        """Play `wav_path` and wait until completion (or kill after `timeout_s`)."""
        if not self.player or not self.wav_path.exists():
            return
        proc = await asyncio.create_subprocess_exec(
            self.player,
            str(self.wav_path),
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            await asyncio.wait_for(proc.wait(), self.timeout_s)
        except TimeoutError:
            proc.kill()
            await proc.wait()
