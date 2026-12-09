# Vesper (Jarvis v2) — Project Guide & Conventions

Vesper is a ground-up rebuild (v2.0.6 target; Phase 1 closed on v2.0.4) of an always-on Linux/KDE voice assistant daemon with a deterministic router, computer control, scheduler, Google Workspace integration, and future cloud/Android clients. No v1 code is copied; v1 lessons are built in from the start.

Reference docs:
- Design: `docs/Jarvis_Voice_Assistant___Design_v2_0_6.md`
- Implementation Plan: `docs/Jarvis_Voice_Assistant___Implementation_Plan_v2_0_6.md`
- Phase 1 Report & Setup: `docs/phase1-report.md`, `docs/setup.md`
- Phase 1 Guides: `docs/Jarvis_Voice_Assistant___Phase_1_Guide_v2_0_4.md`, `docs/Jarvis_Voice_Assistant___Phase_1_Step_7_Agent_Backend_v1_2.md`
- ADRs: `docs/adr/`

## Naming & Paths (Standardized on `vesper`)
- Python package: `src/vesper/`
- CLI entrypoint: `vesperctl` (`vesper.clients.ctl:main`)
- Systemd user units (`deploy/systemd/`): `vesperd.service` and `llama-server.service`
- Config file: `~/.config/vesper/config.toml`
- State / data dirs: `~/.local/state/vesper`, `~/.local/share/vesper`
- System keyring service name: `"vesper"` (checked after `<NAME>_API_KEY` env var in `src/vesper/secrets.py`)
- Never commit secrets or `.env` files; `gitleaks` runs via `.pre-commit-config.yaml`.

## Core Architecture
- **Daemon (`vesper.daemon`):** Single `asyncio` event loop owning state (`StateMachine`), event bus (`EventBus`), turn supervisor (`Supervisor`), local WebSocket/HTTP API (`vesper.api`), audio pipeline, STT, and agent backend.
- **Audio (`vesper.audio`):** `MicThread` starts `PvRecorder` once (16 kHz, mono, int16, 1280 samples / 80 ms) and never stops; feeds a 13-frame pre-roll ring buffer (PTT/hotkey only) and a bounded `asyncio.Queue`. `wake_consumer` scores a 25-frame (2.0 s) window on a dedicated 1-thread `ThreadPoolExecutor` with skip-to-newest and adaptive stride (1 or 2). Always `drain()` stale audio before resuming consumption (after wake cue, agent turn, TTS) and before returning to `IDLE`.
- **STT (`vesper.stt`):** `SarvamStt` opens one realtime translate-mode connection per utterance with a 5 s keepalive ping task (prevents 60 s code-1008 close), cancelling sender/pinger/receiver together in `finally`, wrapped by `CircuitBreaker`. Timeouts: 8 s no-speech, 15 s follow-up, 30 s hard cap.
- **Agent (`vesper.agent`):** Text-in, protocol-events-out behind `AgentBackend` Protocol. `LangChainBackend` uses `create_agent` with `AsyncSqliteSaver` checkpointer and middleware stack: `ToolErrorMiddleware`, `HumanInTheLoopMiddleware` (for `ask_user`), and `ModelCallLimitMiddleware(run_limit=8, exit_behavior="end")`.
- **Protocol (`vesper.protocol`):** Versioned JSON (`v`, `seq`, `turn_id`) over `127.0.0.1` WebSocket (`/ws`) with per-session token (mode `0600`) and Origin check, plus `/health`. Schema exported to `docs/protocol.schema.json` via `scripts/export_schema.py`.

## Mandatory Coding Rules & v1 Lessons
1. **No turn can kill the daemon:** `Supervisor` wraps every turn with timeouts and catch-all exception handling, always returning to `IDLE` in `finally`.
2. **Async-only in `src/vesper/agent/`:** Use `.astream()` / `.ainvoke()` / `.aget_state()`; never use sync `.invoke()`. Always `await conn.close()` on `aiosqlite` connections on shutdown and test teardown.
3. **Date/time in user message:** Prepend `[<timestamp>]\n` to every user message in `LangChainBackend.run()`. Never add a second system message (`llama-server` rejects it).
4. **HITL (`ask_user`) contract:**
   - `ask_user` body raises `RuntimeError` if ever executed (intercepted by middleware).
   - Resume with `{"type": "respond", "message": ...}` (never `reject`, which marks the tool result as an error).
   - Timeouts always resume with `TIMEOUT_NOTE` so threads are never left parked.
   - Restart recovery checks `pending_threads()` on startup and resumes with `None`.
5. **Single-constant magic strings:** Define keys/names once (`ACTION_REQUESTS` in `hitl.py`, `RESULT_KEY` in `wake.py`, `EventType`/`CommandType`/`State` StrEnums in `protocol.py`).
6. **Protocol compatibility:** Adding events/fields is backwards-compatible; renaming/removing requires bumping `PROTOCOL_VERSION` and regenerating `docs/protocol.schema.json`.
7. **Loopback-only local API:** Refuse to bind `vesper.api` to non-loopback addresses.

## Current Decisions & Phase Status
- **Python & Tooling:** Python 3.13, managed with `uv` (`uv.lock` committed), `ruff` (lint + format), `pytest` (`asyncio_mode = "auto"`, `pythonpath = ["src", "."]`).
- **Make targets (`makefile`):** `make test` (`pytest` + `eval-mechanics`), `make lint`, `make fmt`, `make eval` (smoke), `make eval-mechanics` (scripted HITL, no server), `make eval-agent` (live `--backend langchain`).
- **D3 (Wake phrase):** Decided — `"hey vesper"` (`livekit-wakeword` ONNX model, threshold `0.5`, debounce `2.0 s`).
- **D5 (Local model):** Provisional (`docs/adr/0001-local-model.md`) — `unsloth/Qwen3.5-9B-GGUF:Q4_K_M` via `llama-server --jinja -c 131072 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 --host 127.0.0.1 --port 8080` (check `-c` fit on 8 GB laptop GPU), default `temperature = 0.2`.
- **D6 (Popup mechanism):** Decided (`docs/adr/0002-popup.md`) — Option B: frameless PySide6 Qt window + KWin Window Rule, sharing one Qt process with `QSystemTrayIcon`.
- **Phase status:** Phase 1 complete (Gate **G1** passed on dev PC; see `docs/phase1-report.md`); laptop verification pending, entering Phase 2.
- **Eval scope:** Mechanics cases (`scripted`, 6/6) run in `make test`; repeated behaviour cases run in `make eval-agent`; Phase 2/3 eval cases unlock as their capabilities land.
- **Manual test logs:** Save summaries/results of manual live-model checks and probes in `test_output/` (gitignored) with descriptive filenames.
