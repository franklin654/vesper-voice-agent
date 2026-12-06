"""Unified `EntityStore` facade and router entity slot resolvers.

Layer:
    Data / Index. Aggregates `AppIndex`, `FileIndex`, `MusicIndex`,
    `BookmarkIndex`, and `RecentIndex`, provides prefix-routed `get()` /
    `search()` / `pick_entity()`, and registers the `app`, `file`,
    `file_write`, `folder`, and `track` slot resolvers on `SlotRegistry`.

Boundaries:
    - Read/resolve facade only; does not execute desktop or file mutations.

Feature flags:
    - Configured from `Config.files`, `Config.desktop`, and `Config.aliases`.

Concurrency:
    - Async facade on the daemon's `asyncio` event loop; `names()` is
      synchronous for local STT grammar building.

Invariants:
    - `file_write` slot resolution uses `for_write=True` (exact unique match
      required; any fuzzy match triggers disambiguation).
    - Checks `WorkingSet` ordinals and pronouns before searching the index
      for `file` and `folder` slots.

Failure modes:
    - Unknown entity ID prefixes or unmatched queries return `None` / `[]` /
      `Unresolved`.

Side effects:
    - Delegates refreshes to child indexes.

References:
    - Phase 2 Guide v2.0.6 (§4, §7.4), ADR 0003.
"""

import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ..config import Config
from ..db import Db
from ..files.workingset import WorkingSet
from ..router.slots import (
    Ambiguous as SlotAmbiguous,
)
from ..router.slots import (
    Resolved as SlotResolved,
)
from ..router.slots import (
    SlotOutcome,
    SlotRegistry,
    SlotSpec,
)
from ..router.slots import (
    Unresolved as SlotUnresolved,
)
from .apps import AppIndex
from .base import (
    Ambiguous,
    Entity,
    Missing,
    PickOutcome,
    Scored,
    Single,
    stable_path_id,
)
from .bookmarks import BookmarkIndex
from .files import FileIndex
from .music import MusicIndex
from .ranking import pick
from .recents import RecentIndex


class EntityStore:
    """Owns all Phase 2 entity indexes and resolves entity IDs and slot queries."""

    def __init__(
        self,
        *,
        apps: AppIndex,
        files: FileIndex,
        music: MusicIndex,
        bookmarks: BookmarkIndex,
        recents: RecentIndex,
        pick_hi: float = 90.0,
        pick_margin: float = 10.0,
        pick_floor: float = 60.0,
    ):
        """Initialise the store with concrete indexes and `rapidfuzz` pick thresholds."""
        self.apps = apps
        self.files = files
        self.music = music
        self.bookmarks = bookmarks
        self.recents = recents
        self.pick_hi = pick_hi
        self.pick_margin = pick_margin
        self.pick_floor = pick_floor

    @classmethod
    def from_config(cls, cfg: Config, db: Db) -> "EntityStore":
        """Construct a fully wired `EntityStore` from `cfg` and `db`."""
        recents = RecentIndex(
            db,
            roots=cfg.files.allowed_roots,
            deny_paths=cfg.files.deny_paths,
            deny_names=cfg.files.deny_names,
        )
        apps = AppIndex(
            desktop_override=cfg.desktop.override,
            app_aliases=cfg.aliases.apps,
            recent_ids_fn=recents.recent_ids,
        )
        files = FileIndex(
            db,
            roots=cfg.files.allowed_roots,
            deny_paths=cfg.files.deny_paths,
            deny_names=cfg.files.deny_names,
            recent_ids_fn=recents.recent_ids,
        )
        music = MusicIndex(
            music_dirs=cfg.files.music_dirs,
            video_dirs=cfg.files.video_dirs,
            allowed_roots=cfg.files.allowed_roots,
            deny_paths=cfg.files.deny_paths,
            deny_names=cfg.files.deny_names,
            recent_ids_fn=recents.recent_ids,
        )
        bookmarks = BookmarkIndex(enabled=cfg.files.bookmarks_enabled)
        return cls(
            apps=apps,
            files=files,
            music=music,
            bookmarks=bookmarks,
            recents=recents,
            pick_hi=cfg.files.pick_hi,
            pick_margin=cfg.files.pick_margin,
            pick_floor=cfg.files.pick_floor,
        )

    async def refresh_all(self, *, full: bool = False) -> None:
        """Refresh all five child indexes sequentially (recents, apps, files, music, bookmarks)."""
        await self.recents.refresh(full=full)
        await self.apps.refresh(full=full)
        await self.files.refresh(full=full)
        await self.music.refresh(full=full)
        await self.bookmarks.refresh(full=full)

    async def get(self, entity_id: str) -> Entity | None:
        """Resolve an entity by its prefixed ID (`app:`, `file:`, `dir:`, `track:`, `bm:`)."""
        if entity_id.startswith("app:"):
            return await self.apps.get(entity_id)
        if entity_id.startswith(("file:", "dir:")):
            ent = await self.files.get(entity_id)
            if ent is not None:
                return ent
            return await self.music.get(entity_id)
        if entity_id.startswith("track:"):
            return await self.music.get(entity_id)
        if entity_id.startswith("bm:"):
            return await self.bookmarks.get(entity_id)
        return await self.recents.get(entity_id)

    async def search(
        self, kind: str, query: str, *, limit: int = 10, **filters: Any
    ) -> list[Scored]:
        """Search the child index matching `kind` and return ranked `Scored` hits."""
        if kind == "app":
            return await self.apps.search(query, limit=limit, **filters)
        if kind in ("file", "dir", "folder"):
            fkind = "dir" if kind in ("dir", "folder") else "file"
            return await self.files.search(query, limit=limit, kind=fkind, **filters)
        if kind == "track":
            return await self.music.search(query, limit=limit, kind="track", **filters)
        if kind == "bookmark":
            return await self.bookmarks.search(query, limit=limit, **filters)
        if kind == "recent":
            return await self.recents.search(query, limit=limit, **filters)
        return []

    def names(self, kind: str, limit: int = 200) -> list[str]:
        """Return up to `limit` cached entity names synchronously for `kind`."""
        if kind == "app":
            return self.apps.names(limit)
        if kind in ("file", "dir", "folder"):
            return self.files.names(limit)
        if kind == "track":
            return self.music.names(limit)
        if kind == "bookmark":
            return self.bookmarks.names(limit)
        if kind == "recent":
            return self.recents.names(limit)
        return []

    async def pick_entity(
        self,
        kind: str,
        query: str,
        *,
        for_write: bool = False,
        limit: int = 10,
        **filters: Any,
    ) -> PickOutcome:
        """Search `kind` for `query` and apply `pick()` disambiguation rules."""
        scored = await self.search(kind, query, limit=limit, **filters)
        return pick(
            scored,
            hi=self.pick_hi,
            margin=self.pick_margin,
            floor=self.pick_floor,
            for_write=for_write,
        )

    async def resolve_folder_candidates(
        self, query: str, *, roots: Sequence[str] = ()
    ) -> list[Entity]:
        """Resolve multi-segment spoken folder names (e.g. 'Documents Reports') and root folders."""
        tokens = [t for t in query.strip().lower().replace("/", " ").split() if t]
        if not tokens:
            return []

        # Collect all candidate dir entities: allowed_roots themselves + indexed dirs
        seen: dict[str, Entity] = {}
        for r in roots:
            rp = Path(os.path.realpath(Path(r).expanduser()))
            if rp.is_dir():
                eid = stable_path_id("dir", rp)
                seen[eid] = Entity(
                    id=eid,
                    kind="dir",
                    name=rp.name or str(rp),
                    path=str(rp),
                    aliases=(),
                )
        for scored in await self.search("folder", tokens[-1], limit=20):
            seen[scored.entity.id] = scored.entity

        # Match trailing path segments against spoken tokens (e.g. ["documents", "reports"])
        exact_seg: list[Entity] = []
        for ent in seen.values():
            if not ent.path:
                continue
            parts = [p.lower() for p in Path(ent.path).parts]
            if len(parts) >= len(tokens) and parts[-len(tokens) :] == tokens:
                exact_seg.append(ent)
        if exact_seg:
            return exact_seg

        # Fallback: full query search over indexed folders
        return [s.entity for s in await self.search("folder", query, limit=10)]

    def register_slot_resolvers(
        self,
        slot_registry: SlotRegistry,
        *,
        working_set: WorkingSet | None = None,
        cfg: Config | None = None,
    ) -> None:
        """Register entity slot types (`app`, `file`, `file_write`, `folder`, `track`) on `slot_registry`."""
        roots = cfg.files.allowed_roots if cfg is not None else ()

        def _make_resolver(kind: str, label: str, *, for_write: bool = False):
            async def _resolve(raw: str, _spec: SlotSpec) -> SlotOutcome:
                if working_set is not None and kind in ("file", "folder"):
                    ord_ent = working_set.resolve_ordinal(raw)
                    if ord_ent is not None:
                        return SlotResolved(ord_ent.id)
                    if kind == "file":
                        pron = working_set.resolve_file_pronoun(raw)
                        if pron is not None:
                            return SlotResolved(pron.id)
                    else:
                        pron = working_set.resolve_folder_pronoun(raw)
                        if pron is not None:
                            return SlotResolved(pron.id)

                if kind == "folder":
                    cands = await self.resolve_folder_candidates(raw, roots=roots)
                    if len(cands) == 1:
                        return SlotResolved(cands[0].id)
                    if len(cands) > 1:
                        items = [
                            {
                                "n": i,
                                "id": e.id,
                                "label": e.name,
                                "detail": e.path or "",
                                "value": e.id,
                            }
                            for i, e in enumerate(cands[:6], 1)
                        ]
                        return SlotAmbiguous(items, prompt_text="Which folder?")
                    return SlotUnresolved(f"no matching folder: {raw!r}")

                outcome = await self.pick_entity(kind, raw, for_write=for_write)
                if isinstance(outcome, Single):
                    return SlotResolved(outcome.scored.entity.id)
                if isinstance(outcome, Ambiguous):
                    items = [
                        {
                            "n": i,
                            "id": c.entity.id,
                            "label": c.entity.name,
                            "detail": c.entity.path or "",
                            "value": c.entity.id,
                        }
                        for i, c in enumerate(outcome.candidates, 1)
                    ]
                    return SlotAmbiguous(items, prompt_text=f"Which {label}?")
                assert isinstance(outcome, Missing)
                return SlotUnresolved(f"no matching {label}: {raw!r}")

            return _resolve

        slot_registry.register("app", _make_resolver("app", "app"))
        slot_registry.register("file", _make_resolver("file", "file", for_write=False))
        slot_registry.register(
            "file_write", _make_resolver("file", "file", for_write=True)
        )
        slot_registry.register("folder", _make_resolver("folder", "folder"))
        slot_registry.register("track", _make_resolver("track", "track"))
