"""Audio capture, frame fan-out, wake-word detection, cue playback, clip logging, and speaker verification.

Layer:
    Audio. Owns the always-on `MicThread` (`PvRecorder`, 16 kHz mono int16,
    1280 samples / 80 ms), `FrameHub` fan-out queues, `wake_consumer`
    (`livekit-wakeword` ONNX on a dedicated 1-thread executor), `Cue`
    chimes, `WakeLogger` background clip writer, and optional
    `SpeakerVerifier` (`features.speaker_verify`).

Boundaries:
    - Raw PCM audio stays inside `vesper.audio` and `vesper.stt` (and
      `Turn.audio_pcm`, `repr=False`, when `features.speaker_verify` is on);
      never enters `AgentBackend` or logs.

Feature flags:
    - `features.speaker_verify` gates `SpeakerVerifier` (default `False`).

Concurrency:
    - `MicThread` and `WakeLogger` run on dedicated daemon OS threads;
      `wake_consumer` runs ONNX scoring on `predict_pool` (`max_workers=1`)
      and never blocks the `asyncio` event loop.

Invariants:
    - `MicThread` starts `PvRecorder` once and never stops until shutdown.
    - Always `drain()` stale audio before resuming consumption (after wake
      cue, agent turn, or TTS) and before returning to `IDLE`.
    - All ONNX sessions use `ort_options()` (`intra_op=1`, `inter_op=1`,
      spinning off).

Failure modes:
    - Mic hardware failures invoke `on_failure` on the event loop; full
      queues drop oldest frames rather than blocking capture.

Side effects:
    - Captures microphone audio, plays chimes via `pw-play`/`paplay`/`aplay`,
      and writes wake clips / `0600` voiceprint files under
      `~/.local/state/vesper`.

References:
    - Design v2.0.6 (Audio pipeline), ADR 0005.
"""
