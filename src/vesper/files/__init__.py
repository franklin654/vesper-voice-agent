"""Filesystem safety containment, XDG Trash, and short-lived `WorkingSet`.

Layer:
    Data / Files. Provides the single path-validation gate (`safety`), atomic
    reversible XDG Trash operations (`trash`), and short-lived pronoun /
    ordinal resolution (`workingset`) shared by `handlers/files.py` and
    `index/`.

Boundaries:
    - Pure filesystem and in-memory helpers; never executes handlers or
      touches the LLM.

Feature flags:
    - Used when `features.files` or `features.system_handlers` is enabled.

Concurrency:
    - Synchronous filesystem helpers (`safety`, `trash`) called from handlers
      or `asyncio.to_thread`; `WorkingSet` lives on the `asyncio` event loop.

Invariants:
    - Every file operation re-validates paths via `resolve_allowed()` at the
      moment of use.

Failure modes:
    - Raises `PathDenied`, `FileNotFoundError`, `FileExistsError`, or `OSError`.

Side effects:
    - `trash` moves/restores files in `~/.local/share/Trash`.

References:
    - Design v2.0.6 (Files & Safety), Phase 2 Guide v2.0.6 (§7).
"""
