"""System control and built-in handlers (time, calc, volume, media, apps, web, power, net, shot, clip, stats).

Layer:
    Handlers / System. Aggregates registration for always-on built-ins
    (`register_time_handlers`, `register_calc_handlers`) and desktop-backed
    system handlers (`register_system_handlers`).

Boundaries:
    - Registration glue only; delegates all desktop operations to
      `vesper.backends.base.Backends`.

Feature flags:
    - `time` and `calc` are always registered; `register_system_handlers()` is
      gated by `features.system_handlers`.

Concurrency:
    - Registration runs synchronously at daemon start-up; registered handlers
      are async on the daemon's `asyncio` event loop.

Invariants:
    - Handlers requiring desktop adapters declare `needs=(...)` so
      `Registry.apply_backend()` disables unsupported ones cleanly on
      non-KDE desktops.

Failure modes:
    - Duplicate registration raises `ValueError` in `Registry.register()`.

Side effects:
    - Mutates the passed `Registry` only.

References:
    - Phase 2 Guide v2.0.6 (§3, §5).
"""

from ...backends.base import Backends
from ...config import Config
from ...index.store import EntityStore
from ..registry import Registry
from .apps import register_app_handlers
from .calc import register_calc_handlers
from .clip import register_clipboard_handlers
from .media import register_media_handlers
from .net import register_net_handlers
from .power import register_power_handlers
from .shot import register_screenshot_handlers
from .stats import register_stats_handlers
from .time import register_time_handlers
from .volume import register_volume_handlers
from .web import register_web_handlers


def register_system_handlers(
    registry: Registry,
    backends: Backends,
    store: EntityStore,
    cfg: Config,
) -> None:
    """Register all Step 5 desktop/system handlers (gated by `features.system_handlers`)."""
    register_volume_handlers(registry, backends, max_percent=cfg.volume.max_percent)
    register_media_handlers(registry, backends, store, cfg)
    register_app_handlers(registry, backends, store)
    register_web_handlers(registry, backends, store, cfg)
    register_power_handlers(registry, backends)
    register_net_handlers(registry, backends)
    register_screenshot_handlers(registry, backends, store, cfg)
    register_clipboard_handlers(registry, backends)
    register_stats_handlers(registry)


__all__ = [
    "register_calc_handlers",
    "register_system_handlers",
    "register_time_handlers",
]
