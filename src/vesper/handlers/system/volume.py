"""Audio output volume and mute handlers (`volume.*`).

Layer:
    Handlers / System. Controls system output volume and mute state through
    `backends.audio`, respecting `volume.max_percent`.

Boundaries:
    - Model-facing `VolumeSetArgs`, `VolumeStepArgs`, and handler docstrings
      are guarded by `tests/test_tool_descriptions_snapshot.py`.
    - Never invoke directly; execute through `Dispatcher.call()`.

Feature flags:
    - Gated by `features.system_handlers` and `needs=("audio",)`.

Concurrency:
    - Async handlers on the daemon's `asyncio` event loop.

Invariants:
    - Volume targets are clamped to `[0, max_percent]` (from `volume.max_percent`,
      default `100`).
    - All volume/mute handlers are `risk="safe"`, `read_only=False`, and
      return an `Inverse` (`volume.set`, `volume.unmute`, or `volume.mute`)
      so accidental volume changes are undoable.

Failure modes:
    - Backend audio CLI failures are caught by `Dispatcher.call()`.

Side effects:
    - Mutates PipeWire / PulseAudio default sink volume via `backends.audio`.

References:
    - Phase 2 Guide v2.0.6 (§5.3).
"""

from pydantic import BaseModel, Field

from ...backends.base import Backends
from ..ctx import HandlerContext
from ..registry import Handler, Registry
from ..result import Inverse, Result


class VolumeSetArgs(BaseModel):  # noqa: D101  # model-facing: see docs/docstring-conventions.md
    level: int = Field(description="Target volume percentage (0 to 100).")


class VolumeStepArgs(BaseModel):  # noqa: D101  # model-facing: see docs/docstring-conventions.md
    step: int = Field(default=5, ge=1, le=50, description="Volume step percentage.")


def register_volume_handlers(
    registry: Registry, backends: Backends, *, max_percent: int = 100
) -> None:
    """Register `volume.{set,up,down,mute,unmute}` capped at `max_percent`."""

    async def volume_set(ctx: HandlerContext, level: int) -> Result:
        """Set system output volume to a percentage."""
        audio = backends.audio
        assert audio is not None
        prev, _muted = await audio.get_volume()
        target = max(0, min(max_percent, int(level)))
        await audio.set_volume(target)
        return Result(
            ok=True,
            summary=f"Volume {target} percent.",
            data={"level": target, "previous": prev},
            inverse=Inverse(handler_id="volume.set", args={"level": prev}),
        )

    async def volume_up(ctx: HandlerContext, step: int = 5) -> Result:
        """Raise system output volume."""
        audio = backends.audio
        assert audio is not None
        prev, _muted = await audio.get_volume()
        if prev >= max_percent:
            return Result(
                ok=True,
                summary=f"Volume is already at {max_percent} percent.",
                data={"level": prev},
            )
        await audio.adjust_volume(abs(step))
        new_lvl = min(max_percent, prev + abs(step))
        return Result(
            ok=True,
            summary=f"Volume {new_lvl} percent.",
            data={"level": new_lvl, "previous": prev},
            inverse=Inverse(handler_id="volume.set", args={"level": prev}),
        )

    async def volume_down(ctx: HandlerContext, step: int = 5) -> Result:
        """Lower system output volume."""
        audio = backends.audio
        assert audio is not None
        prev, _muted = await audio.get_volume()
        if prev <= 0:
            return Result(
                ok=True,
                summary="Volume is already at 0 percent.",
                data={"level": 0},
            )
        await audio.adjust_volume(-abs(step))
        new_lvl = max(0, prev - abs(step))
        return Result(
            ok=True,
            summary=f"Volume {new_lvl} percent.",
            data={"level": new_lvl, "previous": prev},
            inverse=Inverse(handler_id="volume.set", args={"level": prev}),
        )

    async def volume_mute(ctx: HandlerContext) -> Result:
        """Mute system audio output."""
        audio = backends.audio
        assert audio is not None
        await audio.set_mute(True)
        return Result(
            ok=True,
            summary="Muted.",
            data={"muted": True},
            inverse=Inverse(handler_id="volume.unmute", args={}),
        )

    async def volume_unmute(ctx: HandlerContext) -> Result:
        """Unmute system audio output."""
        audio = backends.audio
        assert audio is not None
        await audio.set_mute(False)
        return Result(
            ok=True,
            summary="Unmuted.",
            data={"muted": False},
            inverse=Inverse(handler_id="volume.mute", args={}),
        )

    registry.register(
        Handler(
            id="volume.set",
            risk="safe",
            read_only=False,
            args_model=VolumeSetArgs,
            needs=("audio",),
            run=volume_set,
        )
    )
    registry.register(
        Handler(
            id="volume.up",
            risk="safe",
            read_only=False,
            args_model=VolumeStepArgs,
            needs=("audio",),
            run=volume_up,
        )
    )
    registry.register(
        Handler(
            id="volume.down",
            risk="safe",
            read_only=False,
            args_model=VolumeStepArgs,
            needs=("audio",),
            run=volume_down,
        )
    )
    registry.register(
        Handler(
            id="volume.mute",
            risk="safe",
            read_only=False,
            needs=("audio",),
            run=volume_mute,
        )
    )
    registry.register(
        Handler(
            id="volume.unmute",
            risk="safe",
            read_only=False,
            needs=("audio",),
            run=volume_unmute,
        )
    )
