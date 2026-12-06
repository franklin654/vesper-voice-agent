"""Music (`track:`) and video (`file:`) library index using `mutagen` tags.

Layer:
    Data / Index. Implements `Index` (`kind="track"`) over `files.music_dirs`
    and `files.video_dirs`, reading audio tags with `mutagen` and falling back
    to filename stems.

Boundaries:
    - Read-only library indexing; playback lives in `handlers/system/media.py`.

Feature flags:
    - Configured via `files.music_dirs` and `files.video_dirs`.

Concurrency:
    - Directory walk and tag reads run off the event loop via
      `asyncio.to_thread` at `nice +10` with `time.sleep(0)` yields.

Invariants:
    - Validates every discovered media file via `resolve_allowed()`.

Failure modes:
    - Corrupt or unsupported audio tags fall back silently to `path.stem`.

Side effects:
    - Reads audio/video file metadata under `music_dirs` and `video_dirs`.

References:
    - Phase 2 Guide v2.0.6 (§4.3).
"""

import asyncio
import contextlib
import os
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ..files.safety import PathDenied, is_denied_name, resolve_allowed
from .base import Entity, Scored, stable_path_id
from .ranking import rank_entities

AUDIO_EXTS = frozenset({".mp3", ".flac", ".ogg", ".opus", ".wav", ".m4a", ".aac"})
VIDEO_EXTS = frozenset({".mp4", ".mkv", ".webm", ".avi", ".mov"})


def _read_audio_tags(path: Path) -> tuple[str, str, str]:
    """Return (title, artist, album) via mutagen if readable, else filename stem."""
    with contextlib.suppress(Exception):
        from mutagen import File as MutagenFile  # type: ignore[import-untyped]

        audio = MutagenFile(path, easy=True)
        if audio is not None and getattr(audio, "tags", None):
            title = str((audio.tags.get("title") or [""])[0]).strip()
            artist = str((audio.tags.get("artist") or [""])[0]).strip()
            album = str((audio.tags.get("album") or [""])[0]).strip()
            return title or path.stem, artist, album
    return path.stem, "", ""


def _scan_media(
    music_dirs: Sequence[str],
    video_dirs: Sequence[str],
    allowed_roots: Sequence[str],
    deny_paths: Sequence[str],
    deny_names: Sequence[str],
) -> dict[str, Entity]:
    with contextlib.suppress(OSError, AttributeError):
        os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 10)

    entities: dict[str, Entity] = {}
    all_roots = list(dict.fromkeys([*allowed_roots, *music_dirs, *video_dirs]))

    def _walk_dirs(dirs: Sequence[str], exts: frozenset[str], is_audio: bool) -> None:
        for raw_root in dirs:
            root = Path(raw_root).expanduser()
            if not root.is_dir():
                continue
            for dirpath, dirnames, filenames in os.walk(root):
                dirnames[:] = [
                    d
                    for d in dirnames
                    if not d.startswith(".") and not is_denied_name(d, deny_names)
                ]
                time.sleep(0)
                for fname in filenames:
                    if fname.startswith(".") or is_denied_name(fname, deny_names):
                        continue
                    ext = Path(fname).suffix.lower()
                    if ext not in exts:
                        continue
                    full = Path(dirpath) / fname
                    try:
                        real = resolve_allowed(full, all_roots, deny_paths, deny_names)
                    except (PathDenied, OSError):
                        continue
                    if is_audio:
                        title, artist, album = _read_audio_tags(real)
                        aliases = [
                            a
                            for a in (
                                artist,
                                album,
                                f"{title} {artist}".strip() if artist else "",
                                real.stem if real.stem != title else "",
                            )
                            if a
                        ]
                        ent = Entity(
                            id=stable_path_id("track", real),
                            kind="track",
                            name=title,
                            aliases=list(dict.fromkeys(aliases)),
                            path=str(real),
                            extra={"artist": artist, "album": album, "ext": ext},
                        )
                    else:
                        ent = Entity(
                            id=stable_path_id("file", real),
                            kind="file",
                            name=real.name,
                            aliases=[real.stem],
                            path=str(real),
                            extra={"kind_hint": "video", "ext": ext},
                        )
                    entities[ent.id] = ent

    _walk_dirs(music_dirs, AUDIO_EXTS, is_audio=True)
    _walk_dirs(video_dirs, VIDEO_EXTS, is_audio=False)
    return entities


class MusicIndex:
    """Indexes tracks from `music_dirs` (`track:`) and videos from `video_dirs`."""

    kind = "track"

    def __init__(
        self,
        *,
        music_dirs: Sequence[str],
        video_dirs: Sequence[str],
        allowed_roots: Sequence[str],
        deny_paths: Sequence[str],
        deny_names: Sequence[str],
        recent_ids_fn=None,
    ):
        """Initialise the media index with music/video roots and path-safety lists."""
        self.music_dirs = list(music_dirs)
        self.video_dirs = list(video_dirs)
        self.allowed_roots = list(allowed_roots)
        self.deny_paths = list(deny_paths)
        self.deny_names = list(deny_names)
        self._recent_ids_fn = recent_ids_fn
        self._entities: dict[str, Entity] = {}

    async def refresh(self, full: bool = False) -> None:
        """Rescan `music_dirs` and `video_dirs` on a low-priority worker thread."""
        self._entities = await asyncio.to_thread(
            _scan_media,
            self.music_dirs,
            self.video_dirs,
            self.allowed_roots,
            self.deny_paths,
            self.deny_names,
        )

    async def search(
        self, query: str, *, limit: int = 10, **filters: Any
    ) -> list[Scored]:
        """Rank indexed tracks/videos against `query` (optionally filtered by `kind`)."""
        kind_filter = filters.get("kind")
        pool = (
            [e for e in self._entities.values() if e.kind == kind_filter]
            if kind_filter
            else list(self._entities.values())
        )
        recent_ids = self._recent_ids_fn() if self._recent_ids_fn else None
        return rank_entities(
            query, pool, limit=limit, recent_ids=recent_ids, use_kind_words=True
        )

    async def get(self, entity_id: str) -> Entity | None:
        """Return the indexed media `Entity` for `entity_id`, or `None`."""
        return self._entities.get(entity_id)

    def names(self, limit: int = 200) -> list[str]:
        """Return up to `limit` track/video display names."""
        return [e.name for e in list(self._entities.values())[:limit]]
