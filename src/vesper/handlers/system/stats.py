"""Local machine telemetry handler (`system.stats`) backed by `psutil`.

Layer:
    Handlers / System. Reports CPU, memory, root-disk, battery, and uptime
    statistics in speakable form.

Boundaries:
    - Model-facing `SystemStatsArgs` and `system_stats` docstrings are
      guarded by `tests/test_tool_descriptions_snapshot.py`.
    - Never invoke directly; execute through `Dispatcher.call()`.

Feature flags:
    - Gated by `features.system_handlers` (requires no desktop backend).

Concurrency:
    - Runs blocking `psutil` sampling (notably `cpu_percent(interval=0.1)`)
      off the event loop via `asyncio.to_thread(_read_stats, kind)`.

Invariants:
    - `system.stats` is `risk="safe"`, `read_only=True`.

Failure modes:
    - Missing battery sensor returns `"No battery detected."` cleanly.

Side effects:
    - Read-only `/proc` and `/sys` queries via `psutil`.

References:
    - Phase 2 Guide v2.0.6 (§5.3).
"""

import asyncio
import time
from typing import Literal

import psutil
from pydantic import BaseModel, Field

from ..ctx import HandlerContext
from ..registry import Handler, Registry
from ..result import Result


class SystemStatsArgs(BaseModel):  # noqa: D101  # model-facing: see docs/docstring-conventions.md
    kind: Literal["cpu", "memory", "disk", "battery", "uptime"] = Field(
        description="Which system metric to report."
    )


def _read_stats(kind: str) -> tuple[str, dict]:
    if kind == "cpu":
        pct = psutil.cpu_percent(interval=0.1)
        return f"CPU usage is {pct:.0f} percent.", {"cpu_percent": pct}
    if kind == "memory":
        vm = psutil.virtual_memory()
        used_gb = (vm.total - vm.available) / (1024**3)
        total_gb = vm.total / (1024**3)
        return (
            f"Memory is {vm.percent:.0f} percent ({used_gb:.1f} of {total_gb:.0f} GB).",
            {
                "percent": vm.percent,
                "used_gb": round(used_gb, 2),
                "total_gb": round(total_gb, 2),
            },
        )
    if kind == "disk":
        du = psutil.disk_usage("/")
        free_gb = du.free / (1024**3)
        return (
            f"Disk is {du.percent:.0f} percent full ({free_gb:.0f} GB free).",
            {"percent": du.percent, "free_gb": round(free_gb, 1)},
        )
    if kind == "battery":
        bat = psutil.sensors_battery()
        if bat is None:
            return "No battery detected.", {"present": False}
        plug = "charging" if bat.power_plugged else "on battery"
        return (
            f"Battery is at {bat.percent:.0f} percent, {plug}.",
            {
                "present": True,
                "percent": round(bat.percent, 1),
                "plugged": bat.power_plugged,
            },
        )
    if kind == "uptime":
        secs = max(0, int(time.time() - psutil.boot_time()))
        hours, rem = divmod(secs, 3600)
        mins = rem // 60
        if hours:
            summary = f"System uptime is {hours} hours {mins} minutes."
        else:
            summary = f"System uptime is {mins} minutes."
        return summary, {"uptime_seconds": secs}
    raise ValueError(f"unknown stats kind: {kind!r}")


def register_stats_handlers(registry: Registry) -> None:
    """Register `system.stats` on `registry`."""

    async def system_stats(
        ctx: HandlerContext,
        kind: Literal["cpu", "memory", "disk", "battery", "uptime"],
    ) -> Result:
        """Report local CPU, memory, disk, battery, or uptime stats."""
        summary, data = await asyncio.to_thread(_read_stats, kind)
        return Result(ok=True, summary=summary, data=data)

    registry.register(
        Handler(
            id="system.stats",
            risk="safe",
            read_only=True,
            args_model=SystemStatsArgs,
            run=system_stats,
        )
    )
