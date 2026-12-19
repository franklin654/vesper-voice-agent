"""App, URL, and media-file launcher using detached systemd scopes."""

import shutil

from ...handlers.proc import Runner, launch_detached, run_cmd


class XdgAppLauncher:
    def __init__(self, runner: Runner = run_cmd):
        self.runner = runner

    async def launch_desktop(self, desktop_path: str) -> None:
        await launch_detached(["gio", "launch", desktop_path], runner=self.runner)

    async def open_url(self, url: str) -> None:
        await launch_detached(["xdg-open", url], runner=self.runner)

    async def play_media_file(self, path: str) -> None:
        if self.runner is not run_cmd or shutil.which("mpv"):
            argv = ["mpv", "--no-terminal", path]
        elif shutil.which("vlc"):
            argv = ["vlc", path]
        else:
            argv = ["xdg-open", path]
        await launch_detached(argv, runner=self.runner)
