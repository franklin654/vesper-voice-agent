"""Vesper (Jarvis v2) always-on Linux / KDE voice assistant package.

Layer:
    Package root for `src/vesper`. Organises the core protocol, configuration,
    SQLite storage, ONNX runtime options, deterministic router, handler
    registry and dispatcher, desktop backends, entity index, scheduler, audio
    and STT pipelines, daemon runtime, thin clients, and evaluation harness.

Boundaries:
    - Keeps top-level imports empty so importing `vesper` never pulls in
      `PySide6`, `onnxruntime`, audio devices, or D-Bus connections.

Feature flags:
    - Individual Phase 2+ capabilities are gated in `vesper.config.Features`.

Concurrency:
    - The runtime daemon (`vesper.daemon`) runs a single `asyncio` event loop
      with a dedicated `MicThread` and single-thread executors for ONNX work.

Invariants:
    - None at package import time.

Failure modes:
    - None at package import time.

Side effects:
    - None.

References:
    - Design v2.0.6, Implementation Plan v2.0.6, Phase 2 Guide v2.0.6.
"""
