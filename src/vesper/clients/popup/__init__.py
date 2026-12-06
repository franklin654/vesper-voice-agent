"""PySide6 StatusNotifier tray icon and frameless Wayland popup client package.

Layer:
    Clients / Desktop UI (`vesper-popup` / `python -m vesper.clients.popup`).
    Implements ADR 0002 (Option B): a single `QApplication` process hosting
    `QSystemTrayIcon` and the non-focus-stealing `"Vesper Popup"` overlay
    window over `QWebSocket`.

Boundaries:
    - Thin WebSocket protocol client only; never imports daemon internals or
      audio modules.

Feature flags:
    - None.

Concurrency:
    - Single Qt GUI event loop (`QApplication.exec()`).

Invariants:
    - Window title is exact `"Vesper Popup"` to match the KDE KWin Window
      Rule (ADR 0002).

Failure modes:
    - Automatically reconnects every `1500` ms and re-reads `api.token_file`
      across `vesperd` restarts.

Side effects:
    - Displays a Qt tray icon and frameless overlay window, connects to
      `ws://127.0.0.1:<port>/ws`, and optionally invokes `notify-send`.

References:
    - ADR 0002 (Listening Popup Mechanism), `docs/setup.md`.
"""

from .app import Popup, VesperOverlayClient, main

__all__ = ["Popup", "VesperOverlayClient", "main"]
