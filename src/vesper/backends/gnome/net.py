"""Wi-Fi (`nmcli`) and Bluetooth (`bluetoothctl`) radio control adapter for GNOME.

Layer:
    Backends / GNOME. Implements `NetworkControl` via NetworkManager and BlueZ
    CLI tools.

Boundaries:
    - Subprocess adapter only; reversible undo inverses live in
      `handlers/system/net.py`.

Feature flags:
    - Active on GNOME when `features.system_handlers` is enabled.

Concurrency:
    - Async subprocess calls on the daemon's `asyncio` event loop.

Invariants:
    - Never invokes `shell=True`.

Failure modes:
    - Non-zero exit codes from `nmcli` or `bluetoothctl` raise `RuntimeError`.

Side effects:
    - Queries or toggles system Wi-Fi and Bluetooth radios.

References:
    - Phase 2 Guide v2.0.6 (§5.3).
"""

from ...handlers.proc import Runner, run_cmd


class NmBluezNetwork:
    """`NetworkControl` implementation backed by `nmcli` and `bluetoothctl`."""

    def __init__(self, runner: Runner = run_cmd):
        """Initialise the network adapter with an optional subprocess `runner`."""
        self.runner = runner

    async def get_wifi(self) -> bool:
        """Return `True` if `nmcli radio wifi` reports `"enabled"`.

        Raises:
            RuntimeError: If `nmcli` exits with a non-zero status.
        """
        rc, out, err = await self.runner("nmcli", "radio", "wifi")
        if rc != 0:
            raise RuntimeError(err.strip() or f"nmcli failed (rc={rc})")
        return out.strip().lower() == "enabled"

    async def set_wifi(self, enabled: bool) -> None:
        """Turn Wi-Fi `"on"` or `"off"` via `nmcli radio wifi`.

        Raises:
            RuntimeError: If `nmcli` exits with a non-zero status.
        """
        state = "on" if enabled else "off"
        rc, _out, err = await self.runner("nmcli", "radio", "wifi", state)
        if rc != 0:
            raise RuntimeError(
                err.strip() or f"nmcli radio wifi {state} failed (rc={rc})"
            )

    async def get_bluetooth(self) -> bool:
        """Return `True` if `bluetoothctl show` reports `"Powered: yes"`.

        Raises:
            RuntimeError: If `bluetoothctl` exits with a non-zero status.
        """
        rc, out, err = await self.runner("bluetoothctl", "show")
        if rc != 0:
            raise RuntimeError(err.strip() or f"bluetoothctl failed (rc={rc})")
        return "powered: yes" in out.lower()

    async def set_bluetooth(self, enabled: bool) -> None:
        """Power Bluetooth `"on"` or `"off"` via `bluetoothctl power`.

        Raises:
            RuntimeError: If `bluetoothctl` exits with a non-zero status.
        """
        state = "on" if enabled else "off"
        rc, _out, err = await self.runner("bluetoothctl", "power", state)
        if rc != 0:
            raise RuntimeError(
                err.strip() or f"bluetoothctl power {state} failed (rc={rc})"
            )
