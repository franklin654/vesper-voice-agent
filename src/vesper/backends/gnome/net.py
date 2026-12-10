"""Wi-Fi (`nmcli`) and Bluetooth (`bluetoothctl`) adapter."""

from ...handlers.proc import Runner, run_cmd


class NmBluezNetwork:
    def __init__(self, runner: Runner = run_cmd):
        self.runner = runner

    async def get_wifi(self) -> bool:
        rc, out, err = await self.runner("nmcli", "radio", "wifi")
        if rc != 0:
            raise RuntimeError(err.strip() or f"nmcli failed (rc={rc})")
        return out.strip().lower() == "enabled"

    async def set_wifi(self, enabled: bool) -> None:
        state = "on" if enabled else "off"
        rc, _out, err = await self.runner("nmcli", "radio", "wifi", state)
        if rc != 0:
            raise RuntimeError(
                err.strip() or f"nmcli radio wifi {state} failed (rc={rc})"
            )

    async def get_bluetooth(self) -> bool:
        rc, out, err = await self.runner("bluetoothctl", "show")
        if rc != 0:
            raise RuntimeError(err.strip() or f"bluetoothctl failed (rc={rc})")
        return "powered: yes" in out.lower()

    async def set_bluetooth(self, enabled: bool) -> None:
        state = "on" if enabled else "off"
        rc, _out, err = await self.runner("bluetoothctl", "power", state)
        if rc != 0:
            raise RuntimeError(
                err.strip() or f"bluetoothctl power {state} failed (rc={rc})"
            )
