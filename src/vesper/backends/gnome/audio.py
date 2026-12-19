"""PipeWire/WirePlumber audio adapter via `wpctl`."""

import re

from ...handlers.proc import Runner, run_cmd

_VOL_RE = re.compile(r"Volume:\s*([0-9]+(?:\.[0-9]+)?)")
SINK = "@DEFAULT_AUDIO_SINK@"


class WpctlAudio:
    def __init__(self, runner: Runner = run_cmd, *, max_percent: int = 100):
        self.runner = runner
        self.max_percent = max_percent

    async def get_volume(self) -> tuple[int, bool]:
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
        flag = "1" if muted else "0"
        rc, _out, err = await self.runner("wpctl", "set-mute", SINK, flag)
        if rc != 0:
            raise RuntimeError(err.strip() or f"wpctl set-mute failed (rc={rc})")
