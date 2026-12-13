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


class AppSearchArgs(BaseModel):  # noqa: D101  # model-facing: see docs/docstring-conventions.md
    query: str = Field(
        description="Application name or keyword to search (for example 'browser', 'firefox', 'terminal')."
    )


def register_app_handlers(
    registry: Registry, backends: Backends, store: EntityStore
) -> None:
    """Register `app.open` and `apps.search` on `registry`."""

    async def app_open(ctx: HandlerContext, app_id: str) -> Result:
        """Launch an installed desktop application by its entity ID."""
        assert backends.apps is not None
        ent = await store.get(app_id)
        if ent is None or not ent.path:
            return Result.error_("I couldn't find that app.")
        await backends.apps.launch_desktop(ent.path)
        await store.recents.record_use(ent)
        return Result(ok=True, summary=f"Opened {ent.name}.", data={"id": ent.id})

    async def apps_search(ctx: HandlerContext, query: str) -> Result:
        """Search installed desktop applications by name and return their entity IDs."""
        hits = await store.search("app", query, limit=8)
        results = [
            {
                "n": i,
                "id": h.entity.id,
                "name": h.entity.name,
                "score": round(h.score, 1),
            }
            for i, h in enumerate(hits, 1)
        ]
        if not results:
            return Result(
                ok=True,
                data={"results": []},
                summary=f"No installed apps found matching {query!r}.",
            )
        listing = ", ".join(f"{r['name']} ({r['id']})" for r in results[:5])
        return Result(
            ok=True,
            data={"results": results},
            summary=f"Found {len(results)} apps: {listing}.",
        )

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
    registry.register(
        Handler(
            id="apps.search",
            risk="safe",
            read_only=True,
            agent_visible=True,
            model_name="search_apps",
            args_model=AppSearchArgs,
            needs=("apps",),
            run=apps_search,
        )
    )
