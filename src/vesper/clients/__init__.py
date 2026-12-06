"""Thin local clients speaking Vesper's loopback HTTP/WebSocket protocol.

Layer:
    Clients. Houses `vesperctl` (`ctl`), the Textual TUI (`tui`), and the
    PySide6 StatusNotifier tray + frameless Wayland overlay (`popup/`).

Boundaries:
    - All clients are decoupled from `vesperd` and communicate strictly over
      `127.0.0.1` HTTP (`/health`, `/prefs`) and WebSocket (`/ws?token=...`)
      or local CLI provisioning helpers (`vesper.setup`, `vesper.secrets`).
    - Never import daemon runtime internals, audio capture, or handlers.

Feature flags:
    - None; clients render protocol events emitted by enabled daemon features.

Concurrency:
    - Each client runs in its own OS process (`asyncio` for `ctl`/`tui`,
      single `QApplication` event loop for `popup`).

Invariants:
    - Reconnecting clients (`tui`, `popup`) re-read `api.token_file` on each
      reconnect and pass `&since=<last_seq>` so daemon restarts survive
      seamlessly.

Failure modes:
    - Daemon restarts or disconnections trigger automatic reconnect loops
      (`1.5` s interval) in `tui` and `popup`, and non-zero exit codes in
      `vesperctl`.

Side effects:
    - Connects to `127.0.0.1:8765`, invokes `systemctl`/`journalctl` in
      `vesperctl`, or displays Qt/Textual UI.

References:
    - Design v2.0.6 (Thin clients), ADR 0002 (Popup mechanism).
"""
