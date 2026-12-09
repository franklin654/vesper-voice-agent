"""Desktop application index built from XDG, Flatpak, and Snap `.desktop` files.

Layer:
    Data / Index. Implements `Index` (`kind="app"`) by scanning XDG
    application directories, filtering `NoDisplay`/`Hidden`/`OnlyShowIn`/
    `NotShowIn`/`TryExec`, and attaching user-configured `[aliases].apps`.

Boundaries:
    - Read-only `.desktop` parsing and in-memory ranking; never launches apps.

Feature flags:
    - Respects `desktop.override` and `aliases.apps`.

Concurrency:
    - Scans directories off the event loop via `asyncio.to_thread(_scan_apps)`.

Invariants:
    - Later directories (e.g. `~/.local/share/applications`) override system
      entries with the same `app:<desktop_id>`.

Failure modes:
    - Unreadable `.desktop` files or directories are silently skipped.

Side effects:
    - Reads `.desktop` files and checks `TryExec` executables on `PATH`.

References:
    - Phase 2 Guide v2.0.6 (§4.3).
"""

import asyncio
import locale
import os
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .base import Entity, Scored
from .ranking import normalize_name, rank_entities


def default_app_dirs() -> list[Path]:
    """Return deduplicated XDG, user, Flatpak, and Snap `.desktop` directories."""
    dirs: list[Path] = []
    xdg = os.environ.get("XDG_DATA_DIRS", "/usr/local/share:/usr/share")
    for part in xdg.split(":"):
        if part:
            dirs.append(Path(part) / "applications")
    dirs.extend(
        [
            Path("~/.local/share/applications").expanduser(),
            Path("~/.local/share/flatpak/exports/share/applications").expanduser(),
            Path("/var/lib/flatpak/exports/share/applications"),
            Path("/var/lib/snapd/desktop/applications"),
        ]
    )
    # Preserve order while deduplicating existing directories.
    seen: set[str] = set()
    out: list[Path] = []
    for d in dirs:
        key = str(d)
        if key not in seen:
            seen.add(key)
            out.append(d)
    return out


def current_desktop_tokens(override: str = "") -> set[str]:
    """Return lowercase desktop tokens from `override` or `XDG_CURRENT_DESKTOP`."""
    raw = override or os.environ.get("XDG_CURRENT_DESKTOP", "")
    return {tok.strip().lower() for tok in raw.split(":") if tok.strip()}


def _parse_desktop_entry(path: Path) -> dict[str, str] | None:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    in_entry = False
    fields: dict[str, str] = {}
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("[") and s.endswith("]"):
            if in_entry:
                break
            in_entry = s == "[Desktop Entry]"
            continue
        if not in_entry or "=" not in s:
            continue
        k, v = s.split("=", 1)
        fields.setdefault(k.strip(), v.strip())
    return fields or None


def _try_exec_exists(try_exec: str) -> bool:
    if not try_exec:
        return True
    p = Path(try_exec)
    if p.is_absolute():
        return p.is_file() and os.access(p, os.X_OK)
    return shutil.which(try_exec) is not None


def _parse_list(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(";") if item.strip()]


def parse_desktop_file(
    path: Path,
    *,
    desktop_tokens: set[str],
    lang: str | None = None,
) -> Entity | None:
    """Parse a `.desktop` file into an `app:` `Entity`, or `None` if hidden/ineligible."""
    fields = _parse_desktop_entry(path)
    if not fields:
        return None
    if fields.get("Type", "Application") != "Application":
        return None
    if fields.get("NoDisplay", "").lower() == "true":
        return None
    if fields.get("Hidden", "").lower() == "true":
        return None

    only_in = {d.lower() for d in _parse_list(fields.get("OnlyShowIn", ""))}
    if only_in and desktop_tokens and not (only_in & desktop_tokens):
        return None
    not_in = {d.lower() for d in _parse_list(fields.get("NotShowIn", ""))}
    if not_in and desktop_tokens and (not_in & desktop_tokens):
        return None

    if not _try_exec_exists(fields.get("TryExec", "")):
        return None

    name = fields.get("Name", "").strip()
    if not name:
        return None

    aliases: list[str] = []
    if lang:
        short_lang = lang.split("_")[0]
        for key in (f"Name[{lang}]", f"Name[{short_lang}]"):
            loc_name = fields.get(key, "").strip()
            if loc_name and loc_name != name:
                aliases.append(loc_name)
    # Also include any English localized Name[...] variants as aliases.
    for k, v in fields.items():
        if k.startswith("Name[en") and k.endswith("]") and v and v != name:
            aliases.append(v)

    generic = fields.get("GenericName", "").strip()
    if generic and generic != name:
        aliases.append(generic)
    for kw in _parse_list(fields.get("Keywords", "")):
        if kw and kw != name:
            aliases.append(kw)

    desktop_id = path.stem
    short_stem = desktop_id.split(".")[-1]
    if short_stem and short_stem.lower() != name.lower():
        aliases.append(short_stem)

    # Deduplicate aliases preserving order.
    dedup_aliases = list(dict.fromkeys(aliases))
    return Entity(
        id=f"app:{desktop_id}",
        kind="app",
        name=name,
        aliases=dedup_aliases,
        path=str(path),
        extra={
            "desktop_id": desktop_id,
            "exec": fields.get("Exec", ""),
            "generic_name": generic,
        },
    )


def _scan_apps(
    dirs: Sequence[Path],
    desktop_tokens: set[str],
    app_aliases: Mapping[str, str],
) -> dict[str, Entity]:
    lang = locale.getlocale()[0]
    by_id: dict[str, Entity] = {}
    for root in dirs:
        if not root.is_dir():
            continue
        try:
            files = sorted(root.glob("*.desktop"))
        except OSError:
            continue
        for desktop_file in files:
            ent = parse_desktop_file(
                desktop_file, desktop_tokens=desktop_tokens, lang=lang
            )
            if ent is None:
                continue
            # Later dirs (e.g., ~/.local/share/applications) override system entries.
            by_id[ent.id] = ent

    # Attach configured aliases (e.g., browser = "firefox").
    if app_aliases:
        for alias_name, target in app_aliases.items():
            t_norm = normalize_name(target, drop_ext=False)
            for ent in by_id.values():
                names = [normalize_name(ent.name, drop_ext=False)] + [
                    normalize_name(a, drop_ext=False) for a in ent.aliases
                ]
                if (
                    t_norm in names or t_norm == ent.extra.get("desktop_id", "").lower()
                ) and alias_name not in ent.aliases:
                    ent.aliases.append(alias_name)
    return by_id


class AppIndex:
    """In-memory desktop application `Index` (`kind="app"`)."""

    kind = "app"

    def __init__(
        self,
        *,
        app_dirs: Sequence[Path] | None = None,
        desktop_override: str = "",
        app_aliases: Mapping[str, str] | None = None,
        recent_ids_fn=None,
    ):
        """Initialise the app index with optional directory, desktop, and alias overrides."""
        self._dirs = list(app_dirs) if app_dirs is not None else default_app_dirs()
        self._desktop_override = desktop_override
        self._app_aliases = dict(app_aliases or {})
        self._recent_ids_fn = recent_ids_fn
        self._entities: dict[str, Entity] = {}

    async def refresh(self, full: bool = False) -> None:
        """Rescan `.desktop` directories on a worker thread."""
        tokens = current_desktop_tokens(self._desktop_override)
        self._entities = await asyncio.to_thread(
            _scan_apps, self._dirs, tokens, self._app_aliases
        )

    async def search(
        self, query: str, *, limit: int = 10, **filters: Any
    ) -> list[Scored]:
        """Rank indexed apps against `query` using `rank_entities()`."""
        recent_ids = self._recent_ids_fn() if self._recent_ids_fn else None
        return rank_entities(
            query,
            self._entities.values(),
            limit=limit,
            recent_ids=recent_ids,
            use_kind_words=False,
        )

    async def get(self, entity_id: str) -> Entity | None:
        """Return the indexed app `Entity` for `entity_id`, or `None`."""
        return self._entities.get(entity_id)

    def names(self, limit: int = 200) -> list[str]:
        """Return up to `limit` unique display names and short spoken aliases for local STT grammar."""
        out: list[str] = []
        seen: set[str] = set()
        for ent in self._entities.values():
            candidates = [ent.name, *(a for a in ent.aliases if len(a.split()) <= 3)]
            for name in candidates:
                low = name.lower().strip()
                if low and low not in seen:
                    seen.add(low)
                    out.append(name)
                if len(out) >= limit:
                    return out
        return out
