"""LangChain `StructuredTool` adapters routing every model tool call through `Dispatcher`.

Layer:
    Agent / Tool Bridge. Converts registered `Handler` objects into LangChain
    `StructuredTool` instances whose coroutine delegates exclusively to
    `Dispatcher.call()` and formats the result via `Result.for_model()`.

Boundaries:
    - Never invokes `Handler.run` directly; every model tool call must pass
      through `Dispatcher.call()` for profile checks, risk policy, untrusted-
      output wrapping, timeout enforcement, and audit logging.
    - Uses `Handler.description` verbatim (model-facing).

Feature flags:
    - None directly; only handlers registered by enabled feature flags appear
      in `Registry`.

Concurrency:
    - `current_turn_var` is a `contextvars.ContextVar` set by
      `LangChainBackend._stream()` for the active async turn so concurrent
      tasks remain isolated on the `asyncio` event loop.

Invariants:
    - Tool names sent to the model come from `Registry.model_name(h)`.
    - Zero-argument handlers receive `_EmptyArgs` so OpenAI-compatible tool
      schemas always have a valid object schema.

Failure modes:
    - Calling `current_turn()` outside an active turn raises `RuntimeError`.
    - Exceptions inside `Dispatcher.call()` are caught by
      `ToolErrorMiddleware` in the agent graph.

Side effects:
    - Delegates side effects to `Dispatcher.call()`.

References:
    - Design v2.0.6 (Single tool-call path), Phase 2 Guide v2.0.6 (§1).
"""

from collections.abc import Callable
from contextvars import ContextVar
from typing import Any

from langchain_core.tools import StructuredTool
from pydantic import BaseModel

from ..handlers.ctx import Turn
from ..handlers.dispatcher import Dispatcher
from ..handlers.registry import Handler, Registry

current_turn_var: ContextVar[Turn | None] = ContextVar("current_turn", default=None)


class _EmptyArgs(BaseModel):
    """Empty Pydantic schema for zero-argument handlers."""


def current_turn() -> Turn:
    """Return the active `Turn` from `current_turn_var`.

    Raises:
        RuntimeError: If called outside an active agent stream.
    """
    turn = current_turn_var.get()
    if turn is None:
        raise RuntimeError("No active Turn in context")
    return turn


def to_langchain(
    h: Handler,
    registry: Registry,
    dispatcher: Dispatcher,
    get_turn: Callable[[], Turn] = current_turn,
) -> StructuredTool:
    """Wrap a registry Handler as a LangChain StructuredTool routed through Dispatcher."""

    async def run(**args: Any) -> str:
        result = await dispatcher.call(h.id, args, turn=get_turn())
        return result.for_model()

    return StructuredTool.from_function(
        coroutine=run,
        name=registry.model_name(h),
        description=h.description or h.id,
        args_schema=h.args_model or _EmptyArgs,
    )


def tools_for_profile(
    registry: Registry,
    dispatcher: Dispatcher,
    profile: str = "core",
    get_turn: Callable[[], Turn] = current_turn,
) -> list[StructuredTool]:
    """Build LangChain tools for every agent-visible handler in `profile`."""
    return [
        to_langchain(h, registry, dispatcher, get_turn)
        for h in registry.agent_tools_for_profile(profile)
    ]
