"""GNOME/XDG application, URL, and media-file launcher using detached systemd scopes.

Layer:
    Backends / GNOME. Implements `AppLauncher` using `gio launch`, `xdg-open`,
    and `mpv`/`vlc`/`xdg-open` launched via `launch_detached()`.

Boundaries:
    - Assumes paths and URLs have already been validated by callers
      (`resolve_allowed()` / `validate_safe_url()`).

Feature flags:
    - Active on GNOME when `features.system_handlers` or `features.files` is on.

Concurrency:
    - Async subprocess launcher on the daemon's `asyncio` event loop.

Invariants:
    - Launches GUI programs detached so they outlive `vesperd` restarts.

Failure modes:
    - Propagates `RuntimeError` or `OSError` from `launch_detached()`.

Side effects:
    - Spawns transient `app-vesper-*` systemd user units or detached child
      processes.

References:
    - Phase 2 Guide v2.0.6 (§5.2, §5.3).
"""

import shutil

from ...handlers.proc import Runner, launch_detached, run_cmd


class XdgAppLauncher:
    """`AppLauncher` implementation using `gio launch`, `xdg-open`, and `mpv`/`vlc`."""

    def __init__(self, runner: Runner = run_cmd):
        """Initialise the launcher with an optional subprocess `runner`."""
        self.runner = runner

    async def launch_desktop(self, desktop_path: str) -> None:
        """Launch a `.desktop` file via `gio launch` in a detached scope."""
        await launch_detached(["gio", "launch", desktop_path], runner=self.runner)

    async def open_url(self, url: str) -> None:
        """Open `url` in the default browser via `xdg-open`."""
        await launch_detached(["xdg-open", url], runner=self.runner)

    async def play_media_file(self, path: str) -> None:
        """Play `path` with `mpv --no-terminal`, falling back to `vlc` or `xdg-open`."""
        if self.runner is not run_cmd or shutil.which("mpv"):
            argv = ["mpv", "--no-terminal", path]
        elif shutil.which("vlc"):
            argv = ["vlc", path]
        else:
            argv = ["xdg-open", path]
        await launch_detached(argv, runner=self.runner)
