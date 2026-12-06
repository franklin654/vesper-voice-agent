"""System clipboard read/write handlers (`clipboard.read`, `clipboard.copy_text`).

Layer:
    Handlers / System. Reads and writes the desktop clipboard through
    `backends.clipboard`.

Boundaries:
    - Model-facing `CopyTextArgs`, `clipboard_read`, and `clipboard_copy_text`
      docstrings are guarded by `tests/test_tool_descriptions_snapshot.py`.
    - Never invoke directly; execute through `Dispatcher.call()`.

Feature flags:
    - Gated by `features.system_handlers` and `needs=("clipboard",)`.

Concurrency:
    - Async handlers on the daemon's `asyncio` event loop.

Invariants:
    - `clipboard.read` is `risk="safe"`, `read_only=True`, and
      `untrusted_output=True` (clipboard text may contain prompt injections).
    - `clipboard.copy_text` intentionally returns no `Inverse` so clipboard
      contents (which may be secrets) are never persisted in `undo_log`.

Failure modes:
    - Backend subprocess failures are caught by `Dispatcher.call()`.

Side effects:
    - Reads or mutates the desktop clipboard via `backends.clipboard`.

References:
    - Phase 2 Guide v2.0.6 (§5.3).
"""

from pydantic import BaseModel, Field

from ...backends.base import Backends
from ..ctx import HandlerContext
from ..registry import Handler, Registry
from ..result import Result


class CopyTextArgs(BaseModel):  # noqa: D101  # model-facing: see docs/docstring-conventions.md
    text: str = Field(description="Text to place on the system clipboard.")


def register_clipboard_handlers(registry: Registry, backends: Backends) -> None:
    """Register `clipboard.read` and `clipboard.copy_text` on `registry`."""

    async def clipboard_read(ctx: HandlerContext) -> Result:
        """Read text from the system clipboard."""
        assert backends.clipboard is not None
        text = await backends.clipboard.read()
        if not text:
            return Result(ok=True, summary="Clipboard is empty.", data="")
        snippet = " ".join(text.split())
        if len(snippet) > 80:
            snippet = snippet[:79] + "..."
        return Result(ok=True, summary=snippet, data=text)

    async def clipboard_copy_text(ctx: HandlerContext, text: str) -> Result:
        """Copy text to the system clipboard."""
        assert backends.clipboard is not None
        await backends.clipboard.copy_text(text)
        return Result(ok=True, summary="Copied to clipboard.")

    registry.register(
        Handler(
            id="clipboard.read",
            risk="safe",
            read_only=True,
            untrusted_output=True,
            needs=("clipboard",),
            run=clipboard_read,
        )
    )
    registry.register(
        Handler(
            id="clipboard.copy_text",
            risk="safe",
            read_only=False,
            args_model=CopyTextArgs,
            needs=("clipboard",),
            run=clipboard_copy_text,
        )
    )
