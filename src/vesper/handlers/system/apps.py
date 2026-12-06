"""Desktop application launching handler (`app.open`).

Layer:
    Handlers / System. Launches installed desktop applications resolved by
    `EntityStore` (`app:*` entity IDs) through `backends.apps`.

Boundaries:
    - Model-facing `AppOpenArgs` and `app_open` docstrings are guarded by
      `tests/test_tool_descriptions_snapshot.py`; do not edit them.
    - Never invoke directly; execute through `Dispatcher.call()`.

Feature flags:
    - Gated by `features.system_handlers` and `needs=("apps",)`.

Concurrency:
    - Async handler on the daemon's `asyncio` event loop.

Invariants:
    - `app.open` is `risk="safe"`, `read_only=False`, and records recent use
      in `EntityStore.recents`.

Failure modes:
    - Missing entity IDs return `Result.error_("I couldn't find that app.")`.

Side effects:
    - Launches a detached desktop application and updates `recent_uses`.

References:
    - Phase 2 Guide v2.0.6 (§5.3).
"""

from pydantic import BaseModel, Field

from ...backends.base import Backends
from ...index.store import EntityStore
from ..ctx import HandlerContext
from ..registry import Handler, Registry
from ..result import Result


class AppOpenArgs(BaseModel):  # noqa: D101  # model-facing: see docs/docstring-conventions.md
    app_id: str = Field(description="Application entity ID (`app:...`).")


def register_app_handlers(
    registry: Registry, backends: Backends, store: EntityStore
) -> None:
    """Register `app.open` on `registry`."""

    async def app_open(ctx: HandlerContext, app_id: str) -> Result:
        """Launch an installed desktop application by its entity ID."""
        assert backends.apps is not None
        ent = await store.get(app_id)
        if ent is None or not ent.path:
            return Result.error_("I couldn't find that app.")
        await backends.apps.launch_desktop(ent.path)
        await store.recents.record_use(ent)
        return Result(ok=True, summary=f"Opened {ent.name}.", data={"id": ent.id})

    registry.register(
        Handler(
            id="app.open",
            risk="safe",
            read_only=False,
            args_model=AppOpenArgs,
            needs=("apps",),
            run=app_open,
        )
    )
