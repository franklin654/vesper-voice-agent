"""Media playback (`media.*`) and local media file (`media.play_file`) handlers.

Layer:
    Handlers / System. Controls MPRIS playback via `backends.media` and plays
    indexed local music/video files via `backends.apps`.

Boundaries:
    - Model-facing `PlayFileArgs` and handler docstrings are guarded by
      `tests/test_tool_descriptions_snapshot.py`; do not edit them.
    - Never invoke directly; execute through `Dispatcher.call()`.

Feature flags:
    - Gated by `features.system_handlers` and `needs=("media",)` / `("apps",)`.

Concurrency:
    - Async handlers on the daemon's `asyncio` event loop.

Invariants:
    - `media.play_file` re-validates the resolved path against
      `allowed_roots + music_dirs + video_dirs` via `resolve_allowed()` before
      playback.
    - All media handlers are `risk="safe"`, `read_only=False`.

Failure modes:
    - Missing or denied media paths return `Result.error_(...)`.

Side effects:
    - Sends MPRIS D-Bus playback commands, launches a local media player, and
      updates `recent_uses`.

References:
    - Phase 2 Guide v2.0.6 (§5.3).
"""

from pydantic import BaseModel, Field

from ...backends.base import Backends
from ...config import Config
from ...files.safety import PathDenied, resolve_allowed
from ...index.store import EntityStore
from ..ctx import HandlerContext
from ..registry import Handler, Registry
from ..result import Result


class PlayFileArgs(BaseModel):  # noqa: D101  # model-facing: see docs/docstring-conventions.md
    file_id: str = Field(
        description="Entity ID (`track:...` or video `file:...`) from search results."
    )


def register_media_handlers(
    registry: Registry, backends: Backends, store: EntityStore, cfg: Config
) -> None:
    """Register `media.{pause,play,play_pause,next,previous,stop,play_file}` on `registry`."""

    async def media_pause(ctx: HandlerContext) -> Result:
        """Pause the currently playing media."""
        assert backends.media is not None
        await backends.media.pause()
        return Result(ok=True, summary="Paused.")

    async def media_play(ctx: HandlerContext) -> Result:
        """Resume or start media playback."""
        assert backends.media is not None
        await backends.media.play()
        return Result(ok=True, summary="Playing.")

    async def media_play_pause(ctx: HandlerContext) -> Result:
        """Toggle media play/pause."""
        assert backends.media is not None
        await backends.media.play_pause()
        return Result(ok=True, summary="Toggled playback.")

    async def media_next(ctx: HandlerContext) -> Result:
        """Skip to the next media track."""
        assert backends.media is not None
        await backends.media.next()
        return Result(ok=True, summary="Next track.")

    async def media_previous(ctx: HandlerContext) -> Result:
        """Go back to the previous media track."""
        assert backends.media is not None
        await backends.media.previous()
        return Result(ok=True, summary="Previous track.")

    async def media_stop(ctx: HandlerContext) -> Result:
        """Stop media playback."""
        assert backends.media is not None
        await backends.media.stop()
        return Result(ok=True, summary="Stopped playback.")

    async def media_now_playing(ctx: HandlerContext) -> Result:
        """Report the currently playing media track and artist."""
        assert backends.media is not None
        info = await backends.media.now_playing()
        if not info:
            return Result(
                ok=True,
                data={"playing": False},
                summary="Nothing is playing right now.",
            )
        title = info.get("title", "").strip()
        artist = info.get("artist", "").strip()
        status = info.get("status", "").strip()
        player = info.get("player", "").strip()
        if not title and status.lower() == "stopped":
            return Result(
                ok=True,
                data={"playing": False, **info},
                summary="Nothing is playing right now.",
            )
        prefix = "Paused" if status.lower() == "paused" else "Now playing"
        if title and artist:
            summary = f"{prefix}: {title} by {artist}."
        elif title:
            summary = f"{prefix}: {title}."
        elif player:
            summary = f"{prefix} on {player}."
        else:
            summary = "Nothing is playing right now."
        return Result(ok=True, data={"playing": True, **info}, summary=summary)

    async def media_play_file(ctx: HandlerContext, file_id: str) -> Result:
        """Play a local music track or video file by its entity ID."""
        assert backends.apps is not None
        ent = await store.get(file_id)
        if ent is None or not ent.path:
            return Result.error_("I couldn't find that media file.")
        all_roots = [
            *cfg.files.allowed_roots,
            *cfg.files.music_dirs,
            *cfg.files.video_dirs,
        ]
        try:
            real = resolve_allowed(
                ent.path, all_roots, cfg.files.deny_paths, cfg.files.deny_names
            )
        except PathDenied:
            return Result.error_("That media file is in a protected location.")
        if not real.is_file():
            return Result.error_("That media file is gone.")
        await backends.apps.play_media_file(str(real))
        await store.recents.record_use(ent)
        return Result(ok=True, summary=f"Playing {ent.name}.", data={"id": ent.id})

    for hid, fn in (
        ("media.pause", media_pause),
        ("media.play", media_play),
        ("media.play_pause", media_play_pause),
        ("media.next", media_next),
        ("media.previous", media_previous),
        ("media.stop", media_stop),
    ):
        registry.register(
            Handler(id=hid, risk="safe", read_only=False, needs=("media",), run=fn)
        )

    registry.register(
        Handler(
            id="media.now_playing",
            risk="safe",
            read_only=True,
            needs=("media",),
            run=media_now_playing,
        )
    )

    registry.register(
        Handler(
            id="media.play_file",
            risk="safe",
            read_only=False,
            args_model=PlayFileArgs,
            needs=("apps",),
            run=media_play_file,
        )
    )
