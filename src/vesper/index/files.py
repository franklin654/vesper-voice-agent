"""SQLite FTS5 + `rapidfuzz` file and folder index with incremental directory-mtime refresh.

Layer:
    Data / Index. Implements Candidate A from ADR 0003 (`FileIndex`),
    indexing `file:` and `dir:` entities under `files.allowed_roots` into
    `vesper.db` (`entities`, `entities_fts`, `dir_mtimes`).

Boundaries:
    - Indexing and search only; file handlers must still re-validate every
      path through `resolve_allowed()` at the moment of use.

Feature flags:
    - Configured via `[files]` (`allowed_roots`, `deny_paths`, `deny_names`).

Concurrency:
    - Directory walking runs off the event loop via `asyncio.to_thread` on a
      low-priority thread (`nice +10`) with `time.sleep(0)` yields between
      directories so wake-word scoring stays below 25 ms p95 (ADR 0003).
    - SQLite reads/writes run on the daemon's `asyncio` event loop.

Invariants:
    - Skips dot-files/directories, `deny_names`, `deny_paths`, and escaping
      symlinks; never follows directory symlinks into loops.
    - File handlers call `upsert_path()` / `remove_path()` immediately after
      mutations so follow-up turns are never stale.

Failure modes:
    - Unreadable directories are skipped; `upsert_path()` returns `None` for
      denied or missing paths.

Side effects:
    - Walks allowed user folders and reads/writes `entities`, `entities_fts`,
      and `dir_mtimes` in `vesper.db`.

References:
    - Phase 2 Guide v2.0.6 (§4.4), ADR 0003.
"""

import asyncio
import contextlib
import json
import os
import re
import threading
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..db import Db
from ..files.safety import (
    PathDenied,
    is_denied_name,
    resolve_allowed,
    resolve_allowed_precomputed,
)
from .base import Entity, Scored, stable_path_id
from .ranking import extract_query_and_exts, normalize_name, rank_entities

_FTS_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _lower_thread_priority() -> None:
    with contextlib.suppress(OSError, AttributeError):
        os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 10)


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _build_entity_for_entry(real_path: Path, is_dir: bool) -> tuple[Entity, str, str]:
    kind = "dir" if is_dir else "file"
    ent_id = stable_path_id(kind, real_path)
    name = real_path.name
    norm = normalize_name(name, drop_ext=not is_dir)
    parent_name = real_path.parent.name
    aliases = [f"{parent_name} {norm}".strip()] if parent_name and is_dir else []
    extra: dict[str, Any] = {"ext": "" if is_dir else real_path.suffix.lower()}
    ent = Entity(
        id=ent_id,
        kind=kind,
        name=name,
        aliases=aliases,
        path=str(real_path),
        extra=extra,
    )
    search_text = " ".join(
        p
        for p in (norm, parent_name.lower() if is_dir else "", extra["ext"].lstrip("."))
        if p
    )
    return ent, norm, search_text


def _walk_incremental(
    roots: Sequence[str],
    deny_paths: Sequence[str],
    deny_names: Sequence[str],
    known_mtimes: dict[str, int],
    *,
    full: bool = False,
) -> tuple[
    dict[str, tuple[int, list[tuple[Entity, str, str]]]],
    set[str],
]:
    """Walk allowed roots on a low-priority worker thread, yielding between directories.

    Returns:
      changed_dirs: {dir_path: (mtime_ns, [(Entity, norm_name, search_text), ...])}
      visited_dirs: set of all live allowed directories discovered
    """
    _lower_thread_priority()
    real_roots = [
        Path(os.path.realpath(Path(r).expanduser()))
        for r in roots
        if Path(r).expanduser().exists()
    ]
    real_denies = [Path(os.path.realpath(Path(d).expanduser())) for d in deny_paths]

    changed_dirs: dict[str, tuple[int, list[tuple[Entity, str, str]]]] = {}
    visited_dirs: set[str] = set()

    def _is_denied_dir(d: Path) -> bool:
        if any(d.is_relative_to(dp) for dp in real_denies):
            return True
        return any(is_denied_name(part, deny_names) for part in d.parts)

    stack: list[Path] = []
    for r in real_roots:
        if r.is_dir() and not _is_denied_dir(r):
            stack.append(r)

    while stack:
        cur = stack.pop()
        cur_str = str(cur)
        if cur_str in visited_dirs:
            continue
        visited_dirs.add(cur_str)
        time.sleep(0)  # yield GIL between directories so wake scoring never starves

        try:
            st = cur.stat()
            entries = list(os.scandir(cur))
        except OSError:
            continue

        mtime_ns = st.st_mtime_ns
        need_rescan = full or known_mtimes.get(cur_str) != mtime_ns
        dir_items: list[tuple[Entity, str, str]] = []

        # Also index the root directory itself so e.g. "Documents" resolves as a folder.
        if cur in real_roots and need_rescan:
            dir_items.append(_build_entity_for_entry(cur, is_dir=True))

        for entry in entries:
            if entry.name.startswith("."):
                continue
            if is_denied_name(entry.name, deny_names):
                continue
            if not need_rescan and not entry.is_dir(follow_symlinks=False):
                continue
            try:
                real_entry = resolve_allowed_precomputed(
                    entry.path, real_roots, real_denies, deny_names
                )
            except (PathDenied, OSError):
                continue
            is_dir = real_entry.is_dir()
            # Avoid infinite symlink loops by checking visited_dirs; only descend real dirs.
            if (
                is_dir
                and not entry.is_symlink()
                and str(real_entry) not in visited_dirs
            ):
                stack.append(real_entry)
            if need_rescan:
                dir_items.append(_build_entity_for_entry(real_entry, is_dir=is_dir))

        if need_rescan:
            changed_dirs[cur_str] = (mtime_ns, dir_items)

    return changed_dirs, visited_dirs


def _row_to_entity(row: Any) -> Entity:
    return Entity(
        id=row["id"],
        kind=row["kind"],
        name=row["name"],
        aliases=json.loads(row["aliases"]),
        path=row["path"],
        extra=json.loads(row["extra"]),
    )


class FileIndex:
    """SQLite FTS5 + rapidfuzz index for files (`file:`) and folders (`dir:`)."""

    kind = "file"

    def __init__(
        self,
        db: Db,
        *,
        roots: Sequence[str],
        deny_paths: Sequence[str],
        deny_names: Sequence[str],
        recent_ids_fn=None,
    ):
        """Initialise the file index backed by `db` and path-safety rules."""
        self.db = db
        self.roots = list(roots)
        self.deny_paths = list(deny_paths)
        self.deny_names = list(deny_names)
        self._recent_ids_fn = recent_ids_fn
        self._top_names: list[str] = []

    async def refresh(self, full: bool = False) -> None:
        """Scan `roots` incrementally by directory `mtime_ns` (or rebuild when `full=True`)."""
        known: dict[str, int] = {}
        if not full:
            async with self.db.conn.execute(
                "SELECT dir_path, mtime_ns FROM dir_mtimes WHERE kind = 'file'"
            ) as cur:
                for row in await cur.fetchall():
                    known[row["dir_path"]] = int(row["mtime_ns"])

        changed_dirs, visited_dirs = await asyncio.to_thread(
            _walk_incremental,
            self.roots,
            self.deny_paths,
            self.deny_names,
            known,
            full=full,
        )

        now = _utc_now()
        conn = self.db.conn
        if full:
            await conn.execute("DELETE FROM entities WHERE kind IN ('file', 'dir')")
            await conn.execute("DELETE FROM entities_fts WHERE kind IN ('file', 'dir')")
            await conn.execute("DELETE FROM dir_mtimes WHERE kind = 'file'")
        else:
            removed_dirs = set(known) - visited_dirs
            for dead_dir in removed_dirs:
                await self._delete_dir_rows(dead_dir)
                await conn.execute(
                    "DELETE FROM dir_mtimes WHERE kind = 'file' AND dir_path = ?",
                    (dead_dir,),
                )

        for dir_path, (mtime_ns, items) in changed_dirs.items():
            if not full:
                await self._delete_dir_rows(dir_path)
            if items:
                entity_rows = [
                    (
                        ent.id,
                        ent.kind,
                        ent.name,
                        norm,
                        json.dumps(ent.aliases),
                        ent.path,
                        dir_path,
                        json.dumps(ent.extra),
                        now,
                    )
                    for ent, norm, _search_text in items
                ]
                fts_rows = [
                    (ent.id, ent.kind, search_text) for ent, _norm, search_text in items
                ]
                await conn.executemany(
                    """
                    INSERT OR REPLACE INTO entities
                        (id, kind, name, norm_name, aliases, path, dir_path, extra, updated_at_utc)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    entity_rows,
                )
                if not full:
                    await conn.executemany(
                        "DELETE FROM entities_fts WHERE id = ?",
                        [(ent.id,) for ent, _, _ in items],
                    )
                await conn.executemany(
                    "INSERT INTO entities_fts (id, kind, search_text) VALUES (?, ?, ?)",
                    fts_rows,
                )
            await conn.execute(
                """
                INSERT OR REPLACE INTO dir_mtimes (kind, dir_path, mtime_ns)
                VALUES ('file', ?, ?)
                """,
                (dir_path, mtime_ns),
            )

        await conn.commit()
        await self._refresh_name_cache()

    async def _delete_dir_rows(self, dir_path: str) -> None:
        conn = self.db.conn
        await conn.execute(
            """
            DELETE FROM entities_fts
            WHERE id IN (
                SELECT id FROM entities
                WHERE kind IN ('file', 'dir') AND dir_path = ?
            )
            """,
            (dir_path,),
        )
        await conn.execute(
            "DELETE FROM entities WHERE kind IN ('file', 'dir') AND dir_path = ?",
            (dir_path,),
        )

    async def upsert_path(self, path: str | os.PathLike[str]) -> Entity | None:
        """Immediately index or update a single file/folder after a Vesper file handler runs."""
        try:
            real = resolve_allowed(path, self.roots, self.deny_paths, self.deny_names)
        except (PathDenied, OSError):
            return None
        if not real.exists():
            await self.remove_path(real)
            return None
        ent, norm, search_text = _build_entity_for_entry(real, is_dir=real.is_dir())
        parent_str = str(real.parent)
        conn = self.db.conn
        await conn.execute(
            """
            INSERT OR REPLACE INTO entities
                (id, kind, name, norm_name, aliases, path, dir_path, extra, updated_at_utc)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ent.id,
                ent.kind,
                ent.name,
                norm,
                json.dumps(ent.aliases),
                ent.path,
                parent_str,
                json.dumps(ent.extra),
                _utc_now(),
            ),
        )
        await conn.execute("DELETE FROM entities_fts WHERE id = ?", (ent.id,))
        await conn.execute(
            "INSERT INTO entities_fts (id, kind, search_text) VALUES (?, ?, ?)",
            (ent.id, ent.kind, search_text),
        )
        await conn.commit()
        return ent

    async def remove_path(self, path: str | os.PathLike[str]) -> None:
        """Remove `path` from `entities` and `entities_fts` immediately after deletion/move."""
        real_str = os.path.realpath(Path(path).expanduser())
        conn = self.db.conn
        await conn.execute(
            "DELETE FROM entities_fts WHERE id IN (SELECT id FROM entities WHERE path = ?)",
            (real_str,),
        )
        await conn.execute("DELETE FROM entities WHERE path = ?", (real_str,))
        await conn.commit()

    async def search(
        self, query: str, *, limit: int = 10, **filters: Any
    ) -> list[Scored]:
        """Query FTS5 (with bounded fallback scan for typos) and rank via `rank_entities()`."""
        target_kind = filters.get("kind")  # "file" | "dir" | None
        kinds = (target_kind,) if target_kind in ("file", "dir") else ("file", "dir")
        q_clean, _exts = extract_query_and_exts(query)
        tokens = _FTS_TOKEN_RE.findall(q_clean.lower())

        candidates: list[Entity] = []
        placeholders = ",".join("?" for _ in kinds)
        if tokens:
            fts_query = " OR ".join(f"{tok}*" for tok in tokens[:6])
            async with self.db.conn.execute(
                f"""
                SELECT e.* FROM entities e
                JOIN entities_fts f ON e.id = f.id
                WHERE f.search_text MATCH ? AND e.kind IN ({placeholders})
                LIMIT 200
                """,
                (fts_query, *kinds),
            ) as cur:
                candidates = [_row_to_entity(r) for r in await cur.fetchall()]

        # Fallback for typo queries that miss FTS prefix tokens (bounded scan).
        if len(candidates) < 20:
            async with self.db.conn.execute(
                f"SELECT * FROM entities WHERE kind IN ({placeholders}) LIMIT 1000",
                kinds,
            ) as cur:
                by_id = {e.id: e for e in candidates}
                for row in await cur.fetchall():
                    if row["id"] not in by_id:
                        by_id[row["id"]] = _row_to_entity(row)
                candidates = list(by_id.values())

        recent_ids = self._recent_ids_fn() if self._recent_ids_fn else None
        return rank_entities(
            query,
            candidates,
            limit=limit,
            recent_ids=recent_ids,
            use_kind_words=True,
        )

    async def get(self, entity_id: str) -> Entity | None:
        """Look up a single `file:` or `dir:` entity by `entity_id`, or `None`."""
        async with self.db.conn.execute(
            "SELECT * FROM entities WHERE id = ? AND kind IN ('file', 'dir')",
            (entity_id,),
        ) as cur:
            row = await cur.fetchone()
        return _row_to_entity(row) if row is not None else None

    async def _refresh_name_cache(self, limit: int = 400) -> None:
        async with self.db.conn.execute(
            """
            SELECT name FROM entities
            WHERE kind IN ('file', 'dir')
            ORDER BY updated_at_utc DESC
            LIMIT ?
            """,
            (limit,),
        ) as cur:
            rows = await cur.fetchall()
        seen: set[str] = set()
        names: list[str] = []
        for row in rows:
            n = normalize_name(row["name"], drop_ext=True)
            if n and n not in seen:
                seen.add(n)
                names.append(n)
        self._top_names = names

    def names(self, limit: int = 200) -> list[str]:
        """Return up to `limit` cached normalised names synchronously for STT grammar."""
        return self._top_names[:limit]
