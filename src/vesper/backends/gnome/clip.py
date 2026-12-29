"""GNOME clipboard adapter (`wl-paste` / `wl-copy` on Wayland, `xclip` / `xsel` X11 fallback).

Layer:
    Backends / GNOME. Implements `Clipboard` for GNOME Wayland and X11
    sessions.

Boundaries:
    - Raw clipboard text I/O only; `untrusted_output=True` tainting and
      no-undo policy are enforced in `handlers/system/clip.py`.

Feature flags:
    - Active on GNOME when `features.system_handlers` is enabled.

Concurrency:
    - Async subprocess calls (2.0 s timeout) on the daemon's `asyncio` event
      loop.

Invariants:
    - Prefers `wl-paste` / `wl-copy` on Wayland; falls back to `xclip` or
      `xsel` on X11 sessions where `wl-clipboard` is unavailable.
    - On live runs (`runner is run_cmd`), `copy_text()` redirects `stdout` and
      `stderr` to `DEVNULL` because `wl-copy` and `xclip -i` fork a background
      selection-owner child that inherits open pipe FDs (which would otherwise
      stall `proc.communicate()` until timeout and kill the selection owner).

Failure modes:
    - Raises `RuntimeError` if no clipboard helper succeeds (or `TimeoutError`
      when propagated from a fake test runner).

Side effects:
    - Reads or writes the desktop clipboard selection via CLI helpers.

References:
    - Phase 2 Guide v2.0.6 (§5.3).
"""

import asyncio
import contextlib
import os
import shutil
import signal

from ...handlers.proc import Runner, run_cmd

_EMPTY_CLIP_MARKERS = (
    "nothing is copied",
    "clipboard is empty",
    "no selection",
    "target string not available",
    "cannot convert",
)


def _is_empty_clipboard_error(err: str) -> bool:
    """Return `True` when a clipboard CLI helper stderr message indicates an unset selection."""
    low = err.lower()
    return any(marker in low for marker in _EMPTY_CLIP_MARKERS)


async def _write_daemon_stdin(
    *argv: str,
    data: bytes,
    timeout: float = 2.0,
) -> int:
    """Feed `data` to a backgrounding clipboard writer (`wl-copy` / `xclip`) without pipe hangs."""
    proc = await asyncio.create_subprocess_exec(
        *argv,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        assert proc.stdin is not None
        proc.stdin.write(data)
        await asyncio.wait_for(proc.stdin.drain(), timeout=timeout)
        proc.stdin.close()
        return int(await asyncio.wait_for(proc.wait(), timeout=timeout) or 0)
    except BaseException:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, signal.SIGKILL)
        with contextlib.suppress(BaseException):
            await proc.wait()
        raise


class GnomeClipboard:
    """`Clipboard` implementation using `wl-paste`/`wl-copy` with `xclip`/`xsel` fallback."""

    def __init__(self, runner: Runner = run_cmd):
        """Initialise the clipboard adapter with an optional subprocess `runner`."""
        self.runner = runner

    async def read(self) -> str:
        """Read current plain-text clipboard contents (empty string when unset).

        Raises:
            RuntimeError: If no clipboard CLI tool is installed or reading fails.
            TimeoutError: If an injected test `runner` times out.
        """
        wl_err: str | None = None
        if self.runner is not run_cmd or shutil.which("wl-paste"):
            try:
                rc, out, err = await self.runner(
                    "wl-paste", "--no-newline", timeout=2.0
                )
                if rc == 0:
                    return out
                if not out and _is_empty_clipboard_error(err):
                    return ""
                wl_err = err.strip() or f"wl-paste failed (rc={rc})"
                if self.runner is not run_cmd:
                    raise RuntimeError(wl_err)
            except TimeoutError:
                if self.runner is not run_cmd:
                    raise
                wl_err = "wl-paste timed out"
        if shutil.which("xclip"):
            rc, out, err = await self.runner(
                "xclip", "-selection", "clipboard", "-o", timeout=2.0
            )
            if rc == 0:
                return out
            if not out and _is_empty_clipboard_error(err):
                return ""
            raise RuntimeError(err.strip() or f"xclip failed (rc={rc})")
        if shutil.which("xsel"):
            rc, out, err = await self.runner(
                "xsel", "--clipboard", "--output", timeout=2.0
            )
            if rc == 0:
                return out
            if not out and _is_empty_clipboard_error(err):
                return ""
            raise RuntimeError(err.strip() or f"xsel failed (rc={rc})")
        if wl_err is not None:
            raise RuntimeError(wl_err)
        raise RuntimeError(
            "No clipboard tool available (install wl-clipboard, xclip, or xsel)."
        )

    async def copy_text(self, text: str) -> None:
        """Copy UTF-8 `text` onto the desktop clipboard (2.0 s timeout per helper).

        Raises:
            RuntimeError: If no clipboard CLI tool is installed or writing fails.
        """
        encoded = text.encode("utf-8")
        if self.runner is not run_cmd:
            rc, _out, err = await self.runner("wl-copy", stdin=encoded, timeout=2.0)
            if rc == 0:
                return
            raise RuntimeError(err.strip() or f"wl-copy failed (rc={rc})")

        wl_err: str | None = None
        if shutil.which("wl-copy"):
            try:
                rc = await _write_daemon_stdin("wl-copy", data=encoded, timeout=2.0)
                if rc == 0:
                    return
                wl_err = f"wl-copy failed (rc={rc})"
            except TimeoutError:
                wl_err = "wl-copy timed out"
            except OSError as exc:
                wl_err = f"wl-copy failed: {exc}"
        if shutil.which("xclip"):
            rc = await _write_daemon_stdin(
                "xclip", "-selection", "clipboard", "-i", data=encoded, timeout=2.0
            )
            if rc == 0:
                return
            raise RuntimeError(f"xclip failed (rc={rc})")
        if shutil.which("xsel"):
            rc, _out, err = await self.runner(
                "xsel", "--clipboard", "--input", stdin=encoded, timeout=2.0
            )
            if rc == 0:
                return
            raise RuntimeError(err.strip() or f"xsel failed (rc={rc})")
        if wl_err is not None:
            raise RuntimeError(wl_err)
        raise RuntimeError(
            "No clipboard tool available (install wl-clipboard, xclip, or xsel)."
        )
