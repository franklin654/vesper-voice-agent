"""Safe async subprocess runner and detached GUI launcher.

Layer:
    Handlers / Subprocess Utility. Used by desktop backends and file/system
    handlers whenever an external CLI tool or GUI application must be invoked.

Boundaries:
    - Never uses `shell=True`; always spawns via `asyncio.create_subprocess_exec`
      with an explicit argument list.

Feature flags:
    - None.

Concurrency:
    - Async-only on the daemon's `asyncio` event loop. Every child runs in its
      own process group (`start_new_session=True`) so timeouts or task
      cancellations kill the entire process group with `SIGKILL`.

Invariants:
    - `run_cmd` enforces `timeout` (seconds, default `5.0`) and never leaves
      orphan child processes behind on timeout or cancellation.
    - `launch_detached` prefers `systemd-run --user --collect --quiet` so GUI
      apps survive `vesperd` restarts, falling back to `start_new_session=True`
      when `systemd-run` is unavailable.

Failure modes:
    - `run_cmd` raises `TimeoutError` on expiry or `FileNotFoundError` if the
      executable does not exist.
    - `launch_detached` raises `ValueError` on empty `argv` or `RuntimeError`
      if a custom test `runner` returns a non-zero exit code.

Side effects:
    - Spawns OS subprocesses and transient systemd user units (`app-vesper-*`).

References:
    - Phase 2 Guide v2.0.6 (§5.2).
"""

import asyncio
import contextlib
import os
import shutil
import signal
import uuid
from collections.abc import Awaitable, Callable

Runner = Callable[..., Awaitable[tuple[int, str, str]]]


async def run_cmd(
    *argv: str,
    timeout: float = 5.0,
    stdin: bytes | None = None,
) -> tuple[int, str, str]:
    """Run a program via argument list (never shell=True). Kills process group on timeout/cancel."""
    proc = await asyncio.create_subprocess_exec(
        *argv,
        stdin=(
            asyncio.subprocess.PIPE if stdin is not None else asyncio.subprocess.DEVNULL
        ),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=True,
    )
    try:
        out, err = await asyncio.wait_for(proc.communicate(stdin), timeout)
    except BaseException:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, signal.SIGKILL)
        with contextlib.suppress(BaseException):
            await proc.wait()
        raise
    return (
        int(proc.returncode or 0),
        out.decode(errors="replace"),
        err.decode(errors="replace"),
    )


async def launch_detached(
    argv: list[str],
    *,
    runner: Runner = run_cmd,
    timeout: float = 5.0,
) -> None:
    """Launch a GUI program in its own transient systemd user unit so it survives daemon restarts."""
    if not argv:
        raise ValueError("argv must not be empty")
    if runner is not run_cmd or shutil.which("systemd-run"):
        unit = f"app-vesper-{uuid.uuid4().hex[:8]}"
        rc, _out, _err = await runner(
            "systemd-run",
            "--user",
            "--collect",
            "--quiet",
            "--property=ExitType=cgroup",
            f"--unit={unit}",
            "--",
            *argv,
            timeout=timeout,
        )
        if rc == 0:
            return
        if runner is not run_cmd:
            raise RuntimeError(f"systemd-run failed with exit code {rc}")
    # Fallback when systemd-run is unavailable or refused (e.g., non-systemd session)
    await asyncio.create_subprocess_exec(
        *argv,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
        start_new_session=True,
    )
