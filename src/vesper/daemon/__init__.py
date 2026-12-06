"""Vesper daemon entrypoint package (`python -m vesper.daemon`).

Layer:
    Daemon / Runtime. Houses `vesper.daemon.__main__`, which wires and runs
    the single `asyncio` event loop for `vesperd` (`MicSupervisor`,
    `FrameHub`, `wake_consumer`, `Session`, `Supervisor`, `CompositeBackend`,
    `JobRunner`, `IndexRefresher`, and the loopback FastAPI/WebSocket API).

Boundaries:
    - Entrypoint wiring only; thin clients (`vesperctl`, popup, TUI) live in
      `vesper.clients` and communicate exclusively over the loopback API.

Feature flags:
    - Reads all `[features]` flags from `~/.config/vesper/config.toml` at
      start-up to decide which handlers, routers, STT, and session modes to
      wire.

Concurrency:
    - Single `asyncio` event loop managing long-lived background tasks in an
      `asyncio.TaskGroup`, plus `MicThread`, `WakeLogger`, and 1-thread ONNX
      executors.

Invariants:
    - Always closes `Db`, `AsyncSqliteSaver`'s `aiosqlite` connection,
      `KWinWindowManager`, `MicSupervisor`, and `WakeLogger` on shutdown.

Failure modes:
    - Recovers parked `ask_user` checkpoint threads on start-up before
      accepting new turns.

Side effects:
    - Opens SQLite DBs, loopback TCP port (`127.0.0.1:8765`), microphone,
      and session D-Bus connections.

References:
    - Design v2.0.6 (Daemon architecture), Phase 2 Guide v2.0.6 (§1–§12).
"""
