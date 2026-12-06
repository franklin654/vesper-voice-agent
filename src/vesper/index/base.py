"""Core entity dataclasses (`Entity`, `Scored`, `PickOutcome`), ID hashers, and `Index` protocol.

Layer:
    Data / Index (Contract). Shared by `AppIndex`, `FileIndex`, `MusicIndex`,
    `BookmarkIndex`, `RecentIndex`, `EntityStore`, and file/system handlers.

Boundaries:
    - Pure value types, deterministic SHA-1 ID helpers, and `Protocol`
      definition; no SQLite or directory walking.

Feature flags:
    - None.

Concurrency:
    - Value types and async `Index` protocol on the `asyncio` event loop.

Invariants:
    - `stable_path_id()` resolves `os.path.realpath` before hashing so IDs
      remain stable across restarts and symlink spellings.

Failure modes:
    - None.

Side effects:
    - `stable_path_id()` calls `os.path.realpath`.

References:
    - Phase 2 Guide v2.0.6 (§4.1), ADR 0003.
"""

import hashlib
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol


@dataclass
class Entity:
    """Indexed desktop entity identified by an opaque ID (`app:`, `file:`, `dir:`, `track:`, `bm:`)."""

    id: str  # app:org.mozilla.firefox | file:<hash> | dir:<hash> | track:<hash> | bm:<hash>
    kind: str  # app | file | dir | track | window | bookmark | recent
    name: str  # what is shown and matched
    aliases: list[str] = field(default_factory=list)
    path: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class Scored:
    """Entity paired with its `rapidfuzz` match score in `[0.0, 100.0]`."""

    entity: Entity
    score: float


@dataclass
class Single:
    """Unambiguous entity selection outcome."""

    scored: Scored


@dataclass
class Ambiguous:
    """Multiple plausible entity candidates requiring user disambiguation."""

    candidates: list[Scored]


@dataclass
class Missing:
    """No indexed entity met the minimum match score floor."""

    pass


PickOutcome = Single | Ambiguous | Missing


def stable_path_id(prefix: str, path: str | os.PathLike[str]) -> str:
    """Deterministic entity ID derived from the real path, stable across restarts."""
    real = os.path.realpath(Path(path).expanduser())
    digest = hashlib.sha1(real.encode("utf-8")).hexdigest()[:12]
    return f"{prefix}:{digest}"


def stable_text_id(prefix: str, key: str) -> str:
    """Deterministic entity ID derived from an arbitrary text key (e.g. bookmark URL)."""
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]
    return f"{prefix}:{digest}"


class Index(Protocol):
    """Protocol implemented by every concrete entity index under `vesper.index`."""

    kind: str

    async def search(
        self, query: str, *, limit: int = 10, **filters: Any
    ) -> list[Scored]:
        """Return up to `limit` entities ranked against `query`."""
        ...

    async def get(self, entity_id: str) -> Entity | None:
        """Look up a single entity by its stable `entity_id`, or `None`."""
        ...

    async def refresh(self, full: bool = False) -> None:
        """Refresh the index incrementally (or from scratch when `full=True`)."""
        ...

    def names(self, limit: int) -> list[str]:
        """Return up to `limit` normalised entity names synchronously (for STT grammar)."""
        ...
