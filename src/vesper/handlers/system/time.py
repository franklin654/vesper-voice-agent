"""Local time (`time.now`) and date (`date.today`) handlers.

Layer:
    Handlers / System (built-in). Reports the current local time and date
    using `ctx.now()` (injectable clock for deterministic tests and evals).

Boundaries:
    - Model-facing `time_now` and `date_today` docstrings are guarded by
      `tests/test_tool_descriptions_snapshot.py`.
    - Never invoke directly; execute through `Dispatcher.call()`.

Feature flags:
    - None; always registered.

Concurrency:
    - Pure async handlers on the daemon's `asyncio` event loop.

Invariants:
    - Both handlers are `risk="safe"`, `read_only=True`, keeping Phase 1
      model names `get_time` and `get_date`.

Failure modes:
    - None.

Side effects:
    - None.

References:
    - Phase 2 Guide v2.0.6 (§3).
"""

from ..ctx import HandlerContext
from ..registry import Handler, Registry
from ..result import Result


def register_time_handlers(registry: Registry) -> None:
    """Register `time.now` (`get_time`) and `date.today` (`get_date`) on `registry`."""

    async def time_now(ctx: HandlerContext) -> Result:
        """Return the current local time."""
        now = ctx.now()
        spoken = now.strftime("%I:%M %p").lstrip("0")
        return Result(
            ok=True,
            summary=f"It's {spoken}.",
            data={"time": now.strftime("%H:%M"), "spoken": spoken},
        )

    async def date_today(ctx: HandlerContext) -> Result:
        """Return today's local date."""
        now = ctx.now()
        spoken = now.strftime("%A, %d %B %Y").replace(" 0", " ")
        return Result(
            ok=True,
            summary=f"Today is {spoken}.",
            data={"date": now.date().isoformat(), "spoken": spoken},
        )

    registry.register(
        Handler(
            id="time.now",
            risk="safe",
            read_only=True,
            model_name="get_time",
            run=time_now,
        )
    )
    registry.register(
        Handler(
            id="date.today",
            risk="safe",
            read_only=True,
            model_name="get_date",
            run=date_today,
        )
    )
