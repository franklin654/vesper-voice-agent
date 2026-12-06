"""Screen brightness (`brightness.*`) and screen-lock (`lock.screen`) handlers.

Layer:
    Handlers / System. Controls display brightness via `backends.brightness`
    and locks the desktop session via `backends.power`.

Boundaries:
    - Model-facing `BrightnessSetArgs`, `BrightnessStepArgs`, and handler
      docstrings are guarded by `tests/test_tool_descriptions_snapshot.py`.
    - `lock.screen` sets `agent_visible=False` (router/command only).
    - Never invoke directly; execute through `Dispatcher.call()`.

Feature flags:
    - Gated by `features.system_handlers` and `needs=("brightness",)` /
      `("power",)`.

Concurrency:
    - Async handlers on the daemon's `asyncio` event loop.

Invariants:
    - Brightness is clamped to `[1, 100]` percent (never `0` so the screen
      cannot be blacked out completely) and returns `Inverse("brightness.set",
      {"level": prev})`.
    - All handlers here are `risk="safe"`, `read_only=False`.

Failure modes:
    - Backend errors are caught by `Dispatcher.call()`.

Side effects:
    - Calls PowerDevil brightness or loginctl/KDE screen-lock APIs.

References:
    - Phase 2 Guide v2.0.6 (§5.3).
"""

from pydantic import BaseModel, Field

from ...backends.base import Backends
from ..ctx import HandlerContext
from ..registry import Handler, Registry
from ..result import Inverse, Result


class BrightnessSetArgs(BaseModel):  # noqa: D101  # model-facing: see docs/docstring-conventions.md
    level: int = Field(description="Target screen brightness percentage (1 to 100).")


class BrightnessStepArgs(BaseModel):  # noqa: D101  # model-facing: see docs/docstring-conventions.md
    step: int = Field(
        default=10, ge=1, le=50, description="Brightness step percentage."
    )


def register_power_handlers(registry: Registry, backends: Backends) -> None:
    """Register `brightness.{set,up,down}` and `lock.screen` on `registry`."""

    async def brightness_set(ctx: HandlerContext, level: int) -> Result:
        """Set screen brightness to a percentage."""
        assert backends.brightness is not None
        prev = await backends.brightness.get_brightness()
        target = max(1, min(100, int(level)))
        await backends.brightness.set_brightness(target)
        return Result(
            ok=True,
            summary=f"Brightness {target} percent.",
            data={"level": target, "previous": prev},
            inverse=Inverse(handler_id="brightness.set", args={"level": prev}),
        )

    async def brightness_up(ctx: HandlerContext, step: int = 10) -> Result:
        """Increase screen brightness."""
        assert backends.brightness is not None
        prev = await backends.brightness.get_brightness()
        if prev >= 100:
            return Result(ok=True, summary="Brightness is already at 100 percent.")
        await backends.brightness.adjust_brightness(abs(step))
        new_lvl = min(100, prev + abs(step))
        return Result(
            ok=True,
            summary=f"Brightness {new_lvl} percent.",
            data={"level": new_lvl, "previous": prev},
            inverse=Inverse(handler_id="brightness.set", args={"level": prev}),
        )

    async def brightness_down(ctx: HandlerContext, step: int = 10) -> Result:
        """Decrease screen brightness."""
        assert backends.brightness is not None
        prev = await backends.brightness.get_brightness()
        if prev <= 1:
            return Result(ok=True, summary="Brightness is already at minimum.")
        await backends.brightness.adjust_brightness(-abs(step))
        new_lvl = max(1, prev - abs(step))
        return Result(
            ok=True,
            summary=f"Brightness {new_lvl} percent.",
            data={"level": new_lvl, "previous": prev},
            inverse=Inverse(handler_id="brightness.set", args={"level": prev}),
        )

    async def lock_screen(ctx: HandlerContext) -> Result:
        """Lock the desktop session."""
        assert backends.power is not None
        await backends.power.lock_screen()
        return Result(ok=True, summary="Locked the screen.")

    registry.register(
        Handler(
            id="brightness.set",
            risk="safe",
            read_only=False,
            args_model=BrightnessSetArgs,
            needs=("brightness",),
            run=brightness_set,
        )
    )
    registry.register(
        Handler(
            id="brightness.up",
            risk="safe",
            read_only=False,
            args_model=BrightnessStepArgs,
            needs=("brightness",),
            run=brightness_up,
        )
    )
    registry.register(
        Handler(
            id="brightness.down",
            risk="safe",
            read_only=False,
            args_model=BrightnessStepArgs,
            needs=("brightness",),
            run=brightness_down,
        )
    )
    registry.register(
        Handler(
            id="lock.screen",
            risk="safe",
            read_only=False,
            agent_visible=False,
            needs=("power",),
            run=lock_screen,
        )
    )
