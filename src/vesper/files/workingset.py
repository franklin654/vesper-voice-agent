"""Short-lived `WorkingSet` for numbered search candidates and pronoun resolution.

Layer:
    Data / Files. Tracks recent file/folder search candidates and last-touched
    entities across follow-up turns (`"open the second one"`, `"copy it
    there"`) until `files.working_set_ttl_s` (default `120.0` s) expires or
    `session.new` clears it.

Boundaries:
    - In-memory state only; never performs filesystem or SQLite I/O.

Feature flags:
    - Configured via `files.working_set_ttl_s`.

Concurrency:
    - Mutated and read on the daemon's single `asyncio` event loop.

Invariants:
    - Expired entries are cleared lazily on the next read or touch.
    - `session.new` clears the working set so pronouns never leak across
      sessions.

Failure modes:
    - Returns `None` when expired, empty, or out of bounds.

Side effects:
    - None.

References:
    - Phase 2 Guide v2.0.6 (§7.4).
"""

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from ..index.base import Entity

_FILE_PRONOUNS = frozenset({"it", "that", "that file", "this file", "the file"})
_FOLDER_PRONOUNS = frozenset(
    {"there", "that folder", "this folder", "the folder", "that directory"}
)


@dataclass
class WorkingSet:
    """Tracks recent numbered candidates and last-referenced entities across turns."""

    ttl_s: float = 120.0
    candidates: list[Entity] = field(default_factory=list)
    last_file: Entity | None = None
    last_folder: Entity | None = None
    last_app: Entity | None = None
    active_window: Entity | None = None
    clock: Callable[[], float] | None = None
    _updated_at: float = 0.0

    def _now(self) -> float:
        return self.clock() if self.clock is not None else time.monotonic()

    def expired(self) -> bool:
        """Return `True` if unset or older than `ttl_s` seconds."""
        if self._updated_at == 0.0:
            return True
        return (self._now() - self._updated_at) > self.ttl_s

    def _check_expiry(self) -> None:
        if self._updated_at != 0.0 and self.expired():
            self.clear()

    def touch(self) -> None:
        """Refresh the monotonic timestamp to extend the TTL window."""
        self._updated_at = self._now()

    def clear(self) -> None:
        """Reset all tracked candidates, last-referenced entities, and timestamp."""
        self.candidates.clear()
        self.last_file = None
        self.last_folder = None
        self.last_app = None
        self.active_window = None
        self._updated_at = 0.0

    def set_candidates(self, entities: Sequence[Entity]) -> None:
        """Replace numbered search candidates (setting `last_file` on a single file hit)."""
        self.candidates = list(entities)
        if len(self.candidates) == 1 and self.candidates[0].kind == "file":
            self.last_file = self.candidates[0]
        self.touch()

    def touch_file(self, entity: Entity) -> None:
        """Record `entity` as `last_file` and refresh TTL."""
        self._check_expiry()
        self.last_file = entity
        self.touch()

    def touch_folder(self, entity: Entity) -> None:
        """Record `entity` as `last_folder` and refresh TTL."""
        self._check_expiry()
        self.last_folder = entity
        self.touch()

    def touch_app(self, entity: Entity) -> None:
        """Record `entity` as `last_app` and refresh TTL."""
        self._check_expiry()
        self.last_app = entity
        self.touch()

    def resolve_ordinal(self, raw: str) -> Entity | None:
        """Resolve a 1-based ordinal or `"last"` against current `candidates`."""
        self._check_expiry()
        if not self.candidates:
            return None
        from ..router.slots import Resolved, SlotSpec, resolve_ordinal

        out = resolve_ordinal(raw, SlotSpec(type="ordinal"))
        if not isinstance(out, Resolved):
            return None
        if out.value == "last":
            self.touch()
            return self.candidates[-1]
        idx = int(out.value)
        if 1 <= idx <= len(self.candidates):
            self.touch()
            return self.candidates[idx - 1]
        return None

    def resolve_file_pronoun(self, raw: str) -> Entity | None:
        """Resolve `"it"` / `"that file"` to `last_file` if unexpired."""
        self._check_expiry()
        if raw.strip().lower() in _FILE_PRONOUNS and self.last_file is not None:
            self.touch()
            return self.last_file
        return None

    def resolve_folder_pronoun(self, raw: str) -> Entity | None:
        """Resolve `"there"` / `"that folder"` to `last_folder` if unexpired."""
        self._check_expiry()
        if raw.strip().lower() in _FOLDER_PRONOUNS and self.last_folder is not None:
            self.touch()
            return self.last_folder
        return None
