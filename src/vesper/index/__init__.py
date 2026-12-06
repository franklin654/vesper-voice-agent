"""Entity indexes for desktop apps, files, music/videos, bookmarks, and recents.

Layer:
    Data / Index. Provides stable, restart-persistent entity IDs (`app:*`,
    `file:*`, `dir:*`, `track:*`, `bm:*`) and fuzzy ranking (`rapidfuzz` +
    SQLite FTS5) behind `EntityStore` and `IndexRefresher`.

Boundaries:
    - Read/index layer only; file handlers still re-validate every resolved
      path via `resolve_allowed()` at the moment of use.

Feature flags:
    - Bookmarks indexing is gated by `files.bookmarks_enabled` (default
      `False`).

Concurrency:
    - Directory walks run on low-priority worker threads (`nice +10`) with
      `time.sleep(0)` GIL yields so wake-word scoring never starves (ADR 0003).

Invariants:
    - Entity IDs are deterministic across restarts (`stable_path_id` /
      `stable_text_id`).

Failure modes:
    - Individual index refresh errors are isolated by `IndexRefresher`,
      serving previous data and emitting `HEALTH(component="index",
      status="degraded")`.

Side effects:
    - Reads `.desktop` files, allowed directories, browser bookmark DBs,
      XBEL recents, and writes `entities`/`entities_fts`/`dir_mtimes`/
      `recent_uses` in `vesper.db`.

References:
    - Design v2.0.6 (Entity index), Phase 2 Guide v2.0.6 (§4), ADR 0003.
"""
