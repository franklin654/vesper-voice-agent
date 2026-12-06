"""Speech-to-text `Stt` protocol and `SttResult` value object.

Layer:
    STT / Contract. Shared interface implemented by `SarvamStt` and
    `HybridStt` and consumed by `vesper.daemon` and `SessionController`.

Boundaries:
    - Pure protocol and dataclass definitions; no network, audio device, or
      model imports.

Feature flags:
    - None.

Concurrency:
    - Async `transcribe()` running on the daemon's `asyncio` event loop.

Invariants:
    - `SttResult.text` is `None` whenever no usable transcript was obtained;
      `reason` explains why (`"final"`, `"no_speech"`, `"hard_cap"`,
      `"error"`, `"cancelled"`, or `"offline_unavailable"`).

Failure modes:
    - Implementations return `SttResult(None, "error", ...)` rather than
      crashing the daemon loop.

Side effects:
    - None.

References:
    - Design v2.0.6 (STT), Phase 2 Guide v2.0.6 (§10).
"""

import asyncio
from dataclasses import dataclass
from typing import Protocol


@dataclass
class SttResult:
    """Outcome of a single utterance transcription (`source`: `"local"`, `"cloud"`, or `"offline"`)."""

    text: str | None  # None means nothing usable was heard
    reason: str  # "final" | "no_speech" | "hard_cap" | "error" | "cancelled"
    source: str = "cloud"  # "local" | "cloud" | "offline"


class Stt(Protocol):
    """Protocol for streaming PCM frame queues into an `SttResult`."""

    async def transcribe(
        self,
        frames: asyncio.Queue[bytes],
        on_partial,
        preroll: list[bytes] | None = None,
    ) -> SttResult:
        """Consume post-drain PCM frames (plus optional PTT `preroll`) until final transcript or timeout."""
        ...
