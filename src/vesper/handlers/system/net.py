"""Wi-Fi and Bluetooth radio toggle handlers (`net.wifi_*`, `net.bluetooth_*`).

Layer:
    Handlers / System. Toggles wireless radios via `backends.network`.

Boundaries:
    - Model-facing handler docstrings are guarded by
      `tests/test_tool_descriptions_snapshot.py`; do not edit them.
    - Never invoke directly; execute through `Dispatcher.call()`.

Feature flags:
    - Gated by `features.system_handlers` and `needs=("network",)`.

Concurrency:
    - Async handlers on the daemon's `asyncio` event loop.

Invariants:
    - All four handlers are `risk="reversible"`, `read_only=False`, and
      return the opposite toggle as `Result.inverse`.

Failure modes:
    - Backend CLI failures are caught by `Dispatcher.call()`.

Side effects:
    - Enables/disables Wi-Fi (`nmcli`) or Bluetooth (`rfkill`) radios.

References:
    - Phase 2 Guide v2.0.6 (§5.3).
"""

from ...backends.base import Backends
from ..ctx import HandlerContext
from ..registry import Handler, Registry
from ..result import Inverse, Result


def register_net_handlers(registry: Registry, backends: Backends) -> None:
    """Register `net.wifi_{on,off}` and `net.bluetooth_{on,off}` on `registry`."""

    async def wifi_on(ctx: HandlerContext) -> Result:
        """Turn Wi-Fi on."""
        assert backends.network is not None
        await backends.network.set_wifi(True)
        return Result(
            ok=True,
            summary="Wi-Fi turned on.",
            inverse=Inverse(handler_id="net.wifi_off", args={}),
        )

    async def wifi_off(ctx: HandlerContext) -> Result:
        """Turn Wi-Fi off."""
        assert backends.network is not None
        await backends.network.set_wifi(False)
        return Result(
            ok=True,
            summary="Wi-Fi turned off.",
            inverse=Inverse(handler_id="net.wifi_on", args={}),
        )

    async def bluetooth_on(ctx: HandlerContext) -> Result:
        """Turn Bluetooth on."""
        assert backends.network is not None
        await backends.network.set_bluetooth(True)
        return Result(
            ok=True,
            summary="Bluetooth turned on.",
            inverse=Inverse(handler_id="net.bluetooth_off", args={}),
        )

    async def bluetooth_off(ctx: HandlerContext) -> Result:
        """Turn Bluetooth off."""
        assert backends.network is not None
        await backends.network.set_bluetooth(False)
        return Result(
            ok=True,
            summary="Bluetooth turned off.",
            inverse=Inverse(handler_id="net.bluetooth_on", args={}),
        )

    for hid, fn in (
        ("net.wifi_on", wifi_on),
        ("net.wifi_off", wifi_off),
        ("net.bluetooth_on", bluetooth_on),
        ("net.bluetooth_off", bluetooth_off),
    ):
        registry.register(
            Handler(
                id=hid,
                risk="reversible",
                read_only=False,
                needs=("network",),
                run=fn,
            )
        )
