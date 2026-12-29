"""PipeWire / WirePlumber audio adapter via `wpctl` for GNOME desktops.

Layer:
    Backends / GNOME. Implements `AudioControl` against `@DEFAULT_AUDIO_SINK@`.

Boundaries:
    - Subprocess adapter only; undo inverses and policy checks live in
      `handlers/system/volume.py` and `Dispatcher`.

Feature flags:
    - Active on GNOME when `features.system_handlers` is enabled.

Concurrency:
    - Async subprocess calls (`wpctl`) on the daemon's `asyncio` event loop.

Invariants:
    - Passes `-l <max_percent / 100>` to `wpctl set-volume` so volume cannot
      exceed `max_percent` (default `100`).

Failure modes:
    - Non-zero `wpctl` exit codes or unparseable output raise `RuntimeError`.

Side effects:
    - Executes `wpctl` to query or mutate the default PipeWire audio sink.

References:
    - Phase 2 Guide v2.0.6 (§5.3).
"""

import re

from ...handlers.proc import Runner, run_cmd

_VOL_RE = re.compile(r"Volume:\s*([0-9]+(?:\.[0-9]+)?)")
SINK = "@DEFAULT_AUDIO_SINK@"


class WpctlAudio:
    """`AudioControl` implementation delegating to WirePlumber's `wpctl` CLI."""

    def __init__(self, runner: Runner = run_cmd, *, max_percent: int = 100):
        """Initialise the adapter with `runner` and volume ceiling `max_percent`."""
        self.runner = runner
        self.max_percent = max_percent

    async def get_volume(self) -> tuple[int, bool]:
        """Return `(percent, muted)` parsed from `wpctl get-volume @DEFAULT_AUDIO_SINK@`.

        Raises:
            RuntimeError: If `wpctl` exits non-zero or produces unexpected output.
        """
        rc, out, err = await self.runner("wpctl", "get-volume", SINK)
        if rc != 0:
            raise RuntimeError(err.strip() or f"wpctl get-volume failed (rc={rc})")
        m = _VOL_RE.search(out)
        if not m:
            raise RuntimeError(f"unexpected wpctl output: {out!r}")
        pct = round(float(m.group(1)) * 100)
        muted = "[MUTED]" in out
        return pct, muted

    async def set_volume(self, percent: int) -> None:
        """Set default sink volume to `percent`, clamped to `[0, max_percent]`.

        Raises:
            RuntimeError: If `wpctl set-volume` fails.
        """
        clamped = max(0, min(self.max_percent, int(percent)))
        limit = f"{self.max_percent / 100:.2f}".rstrip("0").rstrip(".")
        if "." not in limit:
            limit += ".0"
        rc, _out, err = await self.runner(
            "wpctl", "set-volume", "-l", limit, SINK, f"{clamped}%"
        )
        if rc != 0:
            raise RuntimeError(err.strip() or f"wpctl set-volume failed (rc={rc})")

    async def adjust_volume(self, delta: int) -> None:
        """Adjust default sink volume by `delta` percentage points (capped at `max_percent`).

        Raises:
            RuntimeError: If `wpctl set-volume` fails.
        """
        sign = "+" if delta >= 0 else "-"
        step = abs(int(delta))
        limit = f"{self.max_percent / 100:.2f}".rstrip("0").rstrip(".")
        if "." not in limit:
            limit += ".0"
        rc, _out, err = await self.runner(
            "wpctl", "set-volume", "-l", limit, SINK, f"{step}%{sign}"
        )
        if rc != 0:
            raise RuntimeError(err.strip() or f"wpctl set-volume failed (rc={rc})")

    async def set_mute(self, muted: bool) -> None:
        """Mute (`True`) or unmute (`False`) the default sink via `wpctl set-mute`.

        Raises:
            RuntimeError: If `wpctl set-mute` fails.
        """
        flag = "1" if muted else "0"
        rc, _out, err = await self.runner("wpctl", "set-mute", SINK, flag)
        if rc != 0:
            raise RuntimeError(err.strip() or f"wpctl set-mute failed (rc={rc})")
