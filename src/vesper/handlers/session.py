"""Session lifecycle and command-mode handlers (`session.new`, `session.command_*`).

Layer:
    Handlers / Session. Registers router- and command-only handlers for
    rolling over the conversation session (`session.new`) and starting or
    ending a wake-word-free command session (`session.command_start`,
    `session.command_end`).

Boundaries:
    - All handlers registered here set `agent_visible=False` so the LLM
      cannot unilaterally reset sessions or toggle listening modes.
    - Must not be called directly; invoked through `Dispatcher.call()`.

Feature flags:
    - `session.new` is always registered; `session.command_start` and
      `session.command_end` are registered when `features.command_session` is
      enabled and callbacks are wired by the daemon.

Concurrency:
    - Async handlers on the daemon's `asyncio` event loop.

Invariants:
    - `session.new` clears `WorkingSet` via `on_new` when provided.
    - All three handlers are `risk="safe"`, `read_only=False`.

Failure modes:
    - `session.command_start` returns `Result.error_(...)` if command mode is
      disabled or rejected by the session controller.

Side effects:
    - Rotates `SessionIds`, clears in-memory `WorkingSet`, and transitions
      `SessionController` between `IDLE` and `COMMAND_SESSION`.

References:
    - Phase 2 Guide v2.0.6 (§2, §11).
"""

from collections.abc import Callable

from ..session_ids import SessionIds
from .ctx import HandlerContext
from .registry import Handler, Registry
from .result import Result


def register_session_handlers(
    registry: Registry,
    sessions: SessionIds,
    *,
    on_new: Callable[[], None] | None = None,
    on_command_start: Callable[[], bool] | None = None,
    on_command_end: Callable[[], None] | None = None,
) -> None:
    """Register `session.new` and optional command-session handlers (router/command only)."""

    async def session_new(ctx: HandlerContext) -> Result:
        """Start a fresh conversation session."""
        sid = sessions.new("user_command")
        if on_new is not None:
            on_new()
        return Result(
            ok=True,
            summary="Started a new conversation.",
            data={"session_id": sid},
        )

    registry.register(
        Handler(
            id="session.new",
            risk="safe",
            read_only=False,
            agent_visible=False,
            profiles=("core",),
            run=session_new,
        )
    )

    if on_command_start is not None or on_command_end is not None:

        async def command_start(ctx: HandlerContext) -> Result:
            if on_command_start is None or not on_command_start():
                return Result.error_("Command mode is currently disabled.")
            return Result(ok=True, summary="Command mode started.")

        async def command_end(ctx: HandlerContext) -> Result:
            if on_command_end is not None:
                on_command_end()
            return Result(ok=True, summary="Ended command mode.")

        registry.register(
            Handler(
                id="session.command_start",
                risk="safe",
                read_only=False,
                agent_visible=False,
                profiles=("core",),
                run=command_start,
            )
        )
        registry.register(
            Handler(
                id="session.command_end",
                risk="safe",
                read_only=False,
                agent_visible=False,
                profiles=("core",),
                run=command_end,
            )
        )
