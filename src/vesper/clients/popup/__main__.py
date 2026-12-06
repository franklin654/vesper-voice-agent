"""Module entrypoint for `python -m vesper.clients.popup`.

Layer:
    Clients / Desktop UI. Delegates immediately to `vesper.clients.popup.app.main`.

Boundaries:
    - Entrypoint shim only.

Feature flags:
    - None.

Concurrency:
    - Runs Qt's main event loop.

Invariants:
    - Exits with `main()`'s integer return code.

Failure modes:
    - Propagates Qt/display initialisation errors if run without a GUI session.

Side effects:
    - Starts the `QApplication` tray and popup process.

References:
    - ADR 0002.
"""

import sys

from .app import main

if __name__ == "__main__":
    sys.exit(main())
