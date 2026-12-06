"""KDE Spectacle headless screenshot adapter.

Layer:
    Backends / KDE. Implements `Screenshot` using `spectacle -b -n`.

Boundaries:
    - Assumes `dest` has already been validated by `resolve_allowed()` in
      `handlers/system/shot.py`.

Feature flags:
    - Active on KDE when `features.system_handlers` is enabled.

Concurrency:
    - Async subprocess call on the daemon's `asyncio` event loop.

Invariants:
    - Uses `-b` (background) and `-n` (no notification) flags so Spectacle
      never steals focus or pops up a GUI.

Failure modes:
    - Non-zero `spectacle` exit codes raise `RuntimeError`.

Side effects:
    - Creates parent directories and writes a PNG screenshot to `dest`.

References:
    - Phase 2 Guide v2.0.6 (§5.3).
"""

from pathlib import Path

from ...handlers.proc import Runner, run_cmd


class SpectacleScreenshot:
    """`Screenshot` implementation invoking KDE's `spectacle` CLI in background mode."""

    def __init__(self, runner: Runner = run_cmd):
        """Initialise the screenshot adapter with an optional subprocess `runner`."""
        self.runner = runner

    async def take(self, mode: str, dest: Path) -> Path:
        """Capture `"active"` (`-a`) or `"full"` (`-f`) screenshot to `dest`."""
        flag = "-a" if mode == "active" else "-f"
        dest.parent.mkdir(parents=True, exist_ok=True)
        rc, _out, err = await self.runner(
            "spectacle", "-b", "-n", flag, "-o", str(dest)
        )
        if rc != 0:
            raise RuntimeError(err.strip() or f"spectacle failed (rc={rc})")
        return dest
