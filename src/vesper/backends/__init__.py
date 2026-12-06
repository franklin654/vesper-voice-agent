"""Desktop-neutral adapter protocols, environment detection, and desktop implementations.

Layer:
    Backends. Isolates OS and desktop-environment specifics (KDE Plasma 6
    Wayland, D-Bus, PipeWire, NetworkManager, Spectacle) behind async
    `Protocol` interfaces defined in `vesper.backends.base`.

Boundaries:
    - Adapters perform desktop operations only; they never enforce handler
      risk policies, confirmations, or audit logging (`Dispatcher` owns those).

Feature flags:
    - Selected via `desktop.override` or `XDG_CURRENT_DESKTOP`; missing
      adapters cause `Registry.apply_backend()` to disable dependent handlers.

Concurrency:
    - Async-only interfaces executed on the daemon's `asyncio` event loop.

Invariants:
    - Only KDE (`kde` / `plasma`) is implemented in Phase 2; unsupported
      desktops return an empty `Backends` bundle without crashing.

Failure modes:
    - Subprocess or D-Bus errors raise `RuntimeError` or `WindowNotFoundError`
      for handlers and `Dispatcher` to convert into `Result.error_(...)`.

Side effects:
    - Subprocess invocations (`proc.run_cmd` / `launch_detached`) and session
      D-Bus calls in concrete adapters (`backends/kde/`).

References:
    - Design v2.0.6 (Desktop backends), Phase 2 Guide v2.0.6 (§5.1, §6),
      ADR 0003.
"""
