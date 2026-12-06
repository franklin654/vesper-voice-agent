"""Speech-to-text package: `Stt` protocol, Sarvam streaming, local VAD/Vosk/Whisper, and `HybridStt`.

Layer:
    STT. Converts 16 kHz mono int16 PCM frame queues from `FrameHub` into
    `SttResult` transcripts via either cloud streaming (`SarvamStt`) or
    local-first hybrid capture (`HybridStt`: VAD + closed-grammar Vosk ->
    Sarvam replay -> offline `faster-whisper`).

Boundaries:
    - Produces plain-text `SttResult` only; never invokes the router,
      dispatcher, or `AgentBackend`.

Feature flags:
    - `features.local_stt` switches the daemon from `SarvamStt` to `HybridStt`
      (currently `False` pending dev-PC audio calibration; ADR 0006 Part 2).

Concurrency:
    - Async capture and WebSocket streaming on the daemon's `asyncio` event
      loop; CPU-bound Vosk and `faster-whisper` calls run on dedicated
      1-thread executors (`local_stt_pool`, `whisper_pool`).

Invariants:
    - Silero ONNX VAD uses `ort_options()` (single thread, spinning off).
    - `SarvamStt` sends 5 s keepalive pings and cancels sender/pinger/receiver
      together in `finally`.

Failure modes:
    - Cloud errors trip `CircuitBreaker` (3 failures -> 60 s cool-off) and
      degrade to `OfflineOpenRecognizer` under `HybridStt`.

Side effects:
    - Opens realtime WebSocket connections to Sarvam AI and loads local
      VAD/Vosk/Whisper models when `features.local_stt` is enabled.

References:
    - Design v2.0.6 (Speech-to-text), Phase 2 Guide v2.0.6 (§10), ADR 0006
      (Part 2).
"""
