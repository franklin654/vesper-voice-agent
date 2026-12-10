"""GNOME clipboard adapter (`wl-paste`/`wl-copy` on Wayland, `xclip`/`xsel` X11 fallback)."""

import shutil

from ...handlers.proc import Runner, run_cmd


class GnomeClipboard:
    def __init__(self, runner: Runner = run_cmd):
        self.runner = runner

    async def read(self) -> str:
        if self.runner is not run_cmd or shutil.which("wl-paste"):
            try:
                rc, out, err = await self.runner(
                    "wl-paste", "--no-newline", timeout=2.0
                )
                if rc == 0:
                    return out
                if self.runner is not run_cmd:
                    raise RuntimeError(err.strip() or f"wl-paste failed (rc={rc})")
            except TimeoutError:
                if self.runner is not run_cmd:
                    raise
        if shutil.which("xclip"):
            rc, out, err = await self.runner(
                "xclip", "-selection", "clipboard", "-o", timeout=2.0
            )
            if rc == 0:
                return out
            raise RuntimeError(err.strip() or f"xclip failed (rc={rc})")
        if shutil.which("xsel"):
            rc, out, err = await self.runner(
                "xsel", "--clipboard", "--output", timeout=2.0
            )
            if rc == 0:
                return out
            raise RuntimeError(err.strip() or f"xsel failed (rc={rc})")
        raise RuntimeError(
            "No clipboard tool available (install wl-clipboard, xclip, or xsel)."
        )

    async def copy_text(self, text: str) -> None:
        encoded = text.encode("utf-8")
        if self.runner is not run_cmd or shutil.which("wl-copy"):
            rc, _out, err = await self.runner("wl-copy", stdin=encoded, timeout=2.0)
            if rc == 0:
                return
            if self.runner is not run_cmd:
                raise RuntimeError(err.strip() or f"wl-copy failed (rc={rc})")
        if shutil.which("xclip"):
            rc, _out, err = await self.runner(
                "xclip", "-selection", "clipboard", "-i", stdin=encoded, timeout=2.0
            )
            if rc == 0:
                return
            raise RuntimeError(err.strip() or f"xclip failed (rc={rc})")
        if shutil.which("xsel"):
            rc, _out, err = await self.runner(
                "xsel", "--clipboard", "--input", stdin=encoded, timeout=2.0
            )
            if rc == 0:
                return
            raise RuntimeError(err.strip() or f"xsel failed (rc={rc})")
        raise RuntimeError(
            "No clipboard tool available (install wl-clipboard, xclip, or xsel)."
        )
