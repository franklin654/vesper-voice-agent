"""Optional Firefox and Chromium browser bookmark index (off by default).

Layer:
    Data / Index. Implements `Index` (`kind="bookmark"`) when explicitly
    opted in via `files.bookmarks_enabled = true`.

Boundaries:
    - Read-only; copies Firefox `places.sqlite` to a temporary file before
      opening in read-only mode so a live browser lock never fails.

Feature flags:
    - Gated by `files.bookmarks_enabled` (default `False`).

Concurrency:
    - Runs filesystem/SQLite reads off the event loop via `asyncio.to_thread`.

Invariants:
    - Only indexes `http://` and `https://` bookmark URLs.
    - When `enabled=False`, `refresh()` clears entities and `search()`
      returns `[]`.

Failure modes:
    - Missing, locked, or malformed browser files are silently skipped.

Side effects:
    - Reads browser profile bookmark files and creates a short-lived temp copy
      for Firefox `places.sqlite`.

References:
    - Phase 2 Guide v2.0.6 (§4.3).
"""

import asyncio
import json
import shutil
import sqlite3
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .base import Entity, Scored, stable_text_id
from .ranking import rank_entities


def _default_firefox_places() -> list[Path]:
    roots = [
        Path("~/.mozilla/firefox").expanduser(),
        Path("~/snap/firefox/common/.mozilla/firefox").expanduser(),
        Path("~/.var/app/org.mozilla.firefox/.mozilla/firefox").expanduser(),
    ]
    found: list[Path] = []
    for root in roots:
        if root.is_dir():
            found.extend(sorted(root.glob("*/places.sqlite")))
    return found


def _default_chromium_bookmarks() -> list[Path]:
    candidates = [
        Path("~/.config/google-chrome/Default/Bookmarks").expanduser(),
        Path("~/.config/chromium/Default/Bookmarks").expanduser(),
        Path("~/.config/BraveSoftware/Brave-Browser/Default/Bookmarks").expanduser(),
        Path("~/snap/chromium/common/chromium/Default/Bookmarks").expanduser(),
    ]
    return [p for p in candidates if p.is_file()]


def _read_firefox_places(places_path: Path) -> list[Entity]:
    """Copy places.sqlite to a temp file first so a live Firefox lock never fails."""
    if not places_path.is_file():
        return []
    entities: list[Entity] = []
    with tempfile.TemporaryDirectory() as tmp:
        copy_path = Path(tmp) / "places.sqlite"
        try:
            shutil.copy2(places_path, copy_path)
            conn = sqlite3.connect(f"file:{copy_path}?mode=ro", uri=True)
            try:
                cur = conn.execute(
                    """
                    SELECT b.title, p.url
                    FROM moz_bookmarks b
                    JOIN moz_places p ON b.fk = p.id
                    WHERE b.type = 1 AND b.title IS NOT NULL AND p.url LIKE 'http%'
                    """
                )
                for title, url in cur.fetchall():
                    title_s = str(title).strip()
                    url_s = str(url).strip()
                    if not title_s or not url_s:
                        continue
                    host = urlparse(url_s).hostname or ""
                    aliases = [host] if host and host != title_s else []
                    entities.append(
                        Entity(
                            id=stable_text_id("bm", url_s),
                            kind="bookmark",
                            name=title_s,
                            aliases=aliases,
                            path=None,
                            extra={"url": url_s, "browser": "firefox"},
                        )
                    )
            finally:
                conn.close()
        except (OSError, sqlite3.Error):
            return []
    return entities


def _walk_chromium_node(node: dict[str, Any], out: list[Entity]) -> None:
    if node.get("type") == "url":
        title = str(node.get("name", "")).strip()
        url = str(node.get("url", "")).strip()
        if title and url.startswith(("http://", "https://")):
            host = urlparse(url).hostname or ""
            aliases = [host] if host and host != title else []
            out.append(
                Entity(
                    id=stable_text_id("bm", url),
                    kind="bookmark",
                    name=title,
                    aliases=aliases,
                    path=None,
                    extra={"url": url, "browser": "chromium"},
                )
            )
        return
    for child in node.get("children", ()):
        if isinstance(child, dict):
            _walk_chromium_node(child, out)


def _read_chromium_bookmarks(path: Path) -> list[Entity]:
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    out: list[Entity] = []
    for root in (data.get("roots") or {}).values():
        if isinstance(root, dict):
            _walk_chromium_node(root, out)
    return out


def _scan_bookmarks(
    firefox_paths: Sequence[Path], chromium_paths: Sequence[Path]
) -> dict[str, Entity]:
    by_id: dict[str, Entity] = {}
    for p in firefox_paths:
        for ent in _read_firefox_places(p):
            by_id[ent.id] = ent
    for p in chromium_paths:
        for ent in _read_chromium_bookmarks(p):
            by_id[ent.id] = ent
    return by_id


class BookmarkIndex:
    """In-memory browser bookmark `Index` (`kind="bookmark"`), disabled by default."""

    kind = "bookmark"

    def __init__(
        self,
        *,
        enabled: bool = False,
        firefox_paths: Sequence[Path] | None = None,
        chromium_paths: Sequence[Path] | None = None,
    ):
        """Initialise the bookmark index (no-op unless `enabled=True`)."""
        self.enabled = enabled
        self._firefox_paths = list(firefox_paths) if firefox_paths is not None else None
        self._chromium_paths = (
            list(chromium_paths) if chromium_paths is not None else None
        )
        self._entities: dict[str, Entity] = {}

    async def refresh(self, full: bool = False) -> None:
        """Scan Firefox/Chromium bookmarks on a worker thread if `enabled`."""
        if not self.enabled:
            self._entities = {}
            return
        ff = (
            self._firefox_paths
            if self._firefox_paths is not None
            else _default_firefox_places()
        )
        ch = (
            self._chromium_paths
            if self._chromium_paths is not None
            else _default_chromium_bookmarks()
        )
        self._entities = await asyncio.to_thread(_scan_bookmarks, ff, ch)

    async def search(
        self, query: str, *, limit: int = 10, **filters: Any
    ) -> list[Scored]:
        """Rank indexed bookmarks against `query` (returns `[]` when disabled)."""
        if not self.enabled:
            return []
        return rank_entities(
            query, self._entities.values(), limit=limit, use_kind_words=False
        )

    async def get(self, entity_id: str) -> Entity | None:
        """Return the bookmark `Entity` for `entity_id`, or `None`."""
        return self._entities.get(entity_id)

    def names(self, limit: int = 200) -> list[str]:
        """Return up to `limit` bookmark titles."""
        return [e.name for e in list(self._entities.values())[:limit]]
