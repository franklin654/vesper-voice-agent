"""Tool-error isolation middleware for the LangChain agent loop.

Layer:
    Agent / Middleware. Intercepts unhandled exceptions raised by tools during
    an agent turn and converts them into `ToolMessage(..., status="error")`
    results so a single failing tool does not abort the turn.

Boundaries:
    - LangChain middleware only; must not import daemon, audio, or handler
      implementations.

Feature flags:
    - None; always installed in `LangChainBackend`.

Concurrency:
    - Async (`awrap_tool_call`) on the daemon's `asyncio` event loop.

Invariants:
    - Never suppresses `BaseException` (such as `asyncio.CancelledError`),
      only `Exception`.

Failure modes:
    - Logs the full traceback via `vesper.agent` logger and returns a short
      error string to the model.

Side effects:
    - Emits structured error log records on tool exceptions.

References:
    - Phase 1 Step 7 Guide v1.2.
"""

import logging

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import ToolMessage

log = logging.getLogger("vesper.agent")


class ToolErrorMiddleware(AgentMiddleware):
    """Convert tool exceptions into error `ToolMessage` results so one broken tool does not kill the turn."""

    async def awrap_tool_call(self, request, handler):
        """Execute `handler(request)` and return an error `ToolMessage` on any `Exception`."""
        try:
            return await handler(request)
        except Exception as exc:
            log.exception("tool %s failed", request.tool_call["name"])
            return ToolMessage(
                content=f"Tool failed: {type(exc).__name__}: {exc}",
                tool_call_id=request.tool_call["id"],
                name=request.tool_call["name"],
                status="error",
            )
