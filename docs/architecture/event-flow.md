# Event Flow: Microphone to Protocol Events

Derived from `src/vesper/audio/mic.py`, `src/vesper/audio/hub.py`, `src/vesper/audio/wake.py`, `src/vesper/session.py`, `src/vesper/stt/`, `src/vesper/supervisor.py`, `src/vesper/bus.py`, and `src/vesper/api.py`.

```mermaid
flowchart LR
    subgraph OSThread["MicThread (daemon OS thread)"]
        MIC["PvRecorder (16 kHz, 1280 samples / 80 ms)"]
        RING["13-frame preroll ring (~1 s, PTT only)"]
        MIC --> RING
    end

    subgraph Loop["vesperd single asyncio event loop"]
        HUB["FrameHub.publish (call_soon_threadsafe, non-blocking)"]
        WQ["Bounded queue: wake"]
        SQ["Bounded queue: stt"]
        WC["wake_consumer (25-frame / 2.0 s window, skip-to-newest, stride 1 or 2)"]
        SESS["Session (cue -> drain -> transcribe)"]
        STT["SarvamStt or HybridStt (VAD + Vosk -> Sarvam replay -> Whisper)"]
        SUP["Supervisor (turn_s=90 s timeout, catch-all finally)"]
        CB["CompositeBackend (Tier 1 -> Tier 2 -> LangChainBackend)"]
        BUS["EventBus (monotonic seq, 500-event backlog)"]
        API["FastAPI /ws (127.0.0.1, token + Origin)"]

        HUB --> WQ --> WC
        HUB --> SQ --> STT
        WC -- "on_wake (score >= threshold, debounce 2.0 s)" --> SESS
        SESS -- "subscribe stt after cue + drain" --> STT
        STT -- "transcript_partial" --> BUS
        STT -- "transcript_final" --> SESS
        SESS -- "start_text_turn" --> SUP
        SUP --> CB
        CB -- "route_decision / tool_* / token / ask_user / answer / error" --> SUP
        SUP -- "emit + trace.jsonl + force_idle" --> BUS
        BUS --> API
    end

    subgraph Pools["1-thread executors (ort_options: 1 thread, spinning off)"]
        WP["predict_pool (wake ONNX)"]
        LP["local_stt_pool (Vosk)"]
        WHP["whisper_pool (faster-whisper)"]
    end

    MIC -- "call_soon_threadsafe" --> HUB
    RING -. "PTT preroll" .-> SESS
    WC <--> WP
    STT <--> LP
    STT <--> WHP

    API --> CLIENTS["Thin clients (vesperctl, vesper-tui, PySide6 popup/tray)"]
```

## Threading and draining guarantees

1. **Always-on mic:** `MicThread` starts `PvRecorder` once and never stops between turns. If any subscriber queue fills, `FrameHub.publish()` drops the oldest frame rather than blocking the mic thread.
2. **Drain before consuming:** `Session` plays `Cue` to completion and calls `drain()` on the `"wake"` queue before subscribing `"stt"`, and drains again in `finally` before returning to `IDLE` so neither the wake phrase nor the chime is ever transcribed.
3. **Slow-client isolation:** `EventBus.emit()` uses `put_nowait()` on each client's bounded queue (`maxsize=1000`); a stalled client is dropped and reconnects via `/ws?token=...&since=<last_seq>`.
