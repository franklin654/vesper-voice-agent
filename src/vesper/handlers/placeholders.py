"""Phase 2 placeholder handlers for capabilities replaced in Steps 5–8.

Layer:
    Handlers / Placeholders. Registers `math.add` (`add`) and, when their
    corresponding real feature flags are disabled, placeholder implementations
    of `files.search_placeholder` (`search_files`) and
    `reminder.create_placeholder` (`set_reminder`) so Phase 1 eval cases keep
    passing.

Boundaries:
    - `AddArgs`, `SearchFilesArgs`, `SetReminderArgs`, and the nested handler
      functions (`add`, `search_files`, `set_reminder`) are **model-facing**
      and guarded by `tests/test_tool_descriptions_snapshot.py`; do not edit
      their docstrings or field descriptions.

Feature flags:
    - `skip_search_files` mirrors `features.files`; `skip_set_reminder`
      mirrors `features.scheduler`.

Concurrency:
    - Async handlers on the daemon's `asyncio` event loop.

Invariants:
    - Preserves Phase 1 model tool names (`add`, `search_files`, `set_reminder`).

Failure modes:
    - `set_reminder` returns `Result.error_(...)` if `when` is not valid ISO 8601.

Side effects:
    - None (optionally appends to an in-memory `effects` list in evals).

References:
    - Phase 2 Guide v2.0.6 (§1, §3).
"""

from datetime import datetime

from pydantic import BaseModel, Field

from .ctx import HandlerContext
from .registry import Handler, Registry
from .result import Result


class AddArgs(BaseModel):  # noqa: D101  # model-facing: see docs/docstring-conventions.md
    a: int
    b: int


class SearchFilesArgs(BaseModel):  # noqa: D101  # model-facing: see docs/docstring-conventions.md
    query: str = Field(description="File name or search query.")


class SetReminderArgs(BaseModel):  # noqa: D101  # model-facing: see docs/docstring-conventions.md
    when: str = Field(
        description=(
            "ISO 8601 date and time, for example 2026-11-29T09:00+05:30, "
            "worked out from the date line at the top of the user's message."
        )
    )
    text: str = Field(description="What to remind the user about.")


def register_placeholders(
    registry: Registry,
    *,
    effects: list[str] | None = None,
    skip_search_files: bool = False,
    skip_set_reminder: bool = False,
) -> None:
    """Register the remaining placeholder handlers on `registry`."""

    async def add(ctx: HandlerContext, a: int, b: int) -> Result:
        """Add two integers."""
        total = a + b
        return Result(ok=True, summary=str(total), data=total)

    async def search_files(ctx: HandlerContext, query: str) -> Result:
        """Search the user's files by name and return matching paths."""
        matches = ["~/Documents/budget-2026.xlsx"]
        return Result(ok=True, summary=matches[0], data=matches)

    async def set_reminder(ctx: HandlerContext, when: str, text: str) -> Result:
        """Set a reminder. `when` is an ISO 8601 date and time, for example 2026-11-29T09:00+05:30,
        worked out from the date line at the top of the user's message. If the user gave no time, ask."""  # noqa: D205, D209  # model-facing: see docs/docstring-conventions.md
        try:
            at = datetime.fromisoformat(when.strip())
        except ValueError:
            return Result.error_(
                "Not saved: 'when' must be an ISO 8601 date and time. Work it out from the date line, "
                "or use ask_user if the user gave no time."
            )
        if at.tzinfo is None:
            at = at.astimezone()
        if effects is not None:
            effects.append("reminder.create")
        summary = f"Reminder saved: {text!r} at {at.isoformat()}"
        return Result(
            ok=True,
            summary=summary,
            data={"text": text, "when": at.isoformat()},
        )

    registry.register(
        Handler(
            id="math.add",
            risk="safe",
            read_only=True,
            model_name="add",
            args_model=AddArgs,
            run=add,
        )
    )
    if not skip_search_files:
        registry.register(
            Handler(
                id="files.search_placeholder",
                risk="safe",
                read_only=True,
                model_name="search_files",
                args_model=SearchFilesArgs,
                run=search_files,
            )
        )
    if not skip_set_reminder:
        registry.register(
            Handler(
                id="reminder.create_placeholder",
                risk="safe",
                read_only=False,
                model_name="set_reminder",
                args_model=SetReminderArgs,
                run=set_reminder,
            )
        )
