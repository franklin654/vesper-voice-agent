"""Always-on wake-word consumer (`"hey vesper"`) with skip-to-newest and adaptive stride.

Layer:
    Audio / Wake Word. Consumes 80 ms PCM frames from `FrameHub` while
    `StateMachine` is `IDLE`, maintains a 25-frame (2.0 s) rolling window,
    and runs `livekit-wakeword` ONNX inference on the dedicated 1-thread
    `predict_pool` executor.

Boundaries:
    - Scoring and trigger notification only; never transitions `StateMachine`
      or opens STT directly (delegates via `on_wake` callback).

Feature flags:
    - Configured via `[wakeword]` (`model`, `threshold`, `debounce_s`,
      `slow_ms`, `fast_ms`, `near_miss_threshold`, `near_miss_interval_s`).

Concurrency:
    - `wake_consumer` runs as an `asyncio` task on the daemon's event loop,
      offloading `model.predict(buf)` to `predict_pool` (`max_workers=1`).

Invariants:
    - `RESULT_KEY = "hey_vesper"` is the single constant for the model output
      key; `WINDOW_FRAMES = 25` (2.0 s at 80 ms/frame).
    - Uses `ort_options()` (`intra_op=1`, `inter_op=1`, spinning off).
    - Skips stale queued frames (scoring only the newest window) and adapts
      stride between `1` and `2` using `wakeword.slow_ms` / `fast_ms` (ms).
    - Discards detections if state left `IDLE` while `predict()` was running.
    - Callers must call `drain()` before resuming consumption after cues,
      turns, or TTS, and before returning to `IDLE`.

Failure modes:
    - Model loading raises `FileNotFoundError` / `RuntimeError` at start-up.

Side effects:
    - Loads the ONNX wake-word model on CPU and invokes `on_wake` /
      `on_near_miss` callbacks.

References:
    - Design v2.0.6 (Wake word), `docs/phase1-report.md`.
"""

import asyncio
import logging
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from livekit.wakeword import WakeWordModel

from ..config import Wakeword
from ..ort import ort_options
from ..state import StateMachine

log = logging.getLogger(__name__)

WINDOW_FRAMES = 25  # 25 x 80 ms = 2.0 s = 32,000 samples
RESULT_KEY = "hey_vesper"  # the one place this key is spelled


def _onnx_session_options():
    return ort_options()


def load_model(path: Path):
    """Load a `livekit-wakeword` ONNX `WakeWordModel` from `path` with `ort_options()`."""
    from livekit.wakeword import (
        WakeWordModel,  # verify the import path against the installed package
    )

    return WakeWordModel(
        models=[str(path)],
        sess_options=_onnx_session_options(),
    )  # confirmed in Phase 0: keyword is `models`, a list


predict_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="wake")


class WakeStats:
    """Read by the wake logger and the latency baseline."""

    def __init__(self):
        """Initialise running stride (`1`), EMA latency (`40.0` ms), and frame counters."""
        self.stride, self.avg_ms, self.skipped, self.scored = 1, 40.0, 0, 0


async def wake_consumer(
    queue: asyncio.Queue,
    model: WakeWordModel,
    state: StateMachine,
    cfg: Wakeword,
    on_wake: Callable[[float, np.ndarray], Any],
    stats: WakeStats | None = None,
    *,
    on_near_miss: Callable[[float, np.ndarray], Any] | None = None,
):
    """Consume `queue` frames while `IDLE`, scoring the 2.0 s window on `predict_pool`."""
    stats = stats or WakeStats()
    loop = asyncio.get_running_loop()
    window: deque[np.ndarray] = deque(maxlen=WINDOW_FRAMES)
    last_wake, last_near_miss, tick = 0.0, 0.0, 0
    near_miss_min = getattr(cfg, "near_miss_threshold", 0.3)
    near_miss_interval = getattr(cfg, "near_miss_interval_s", 10.0)
    while True:
        frame = await queue.get()
        if state.get() != "IDLE":  # not our turn: discard and keep the window empty
            window.clear()
            continue
        window.append(np.asarray(frame, dtype=np.int16))
        while (
            not queue.empty()
        ):  # fell behind: fold in what is waiting, score the newest
            window.append(np.asarray(queue.get_nowait(), dtype=np.int16))
            stats.skipped += 1
        if len(window) < WINDOW_FRAMES:
            continue
        tick = (tick + 1) % stats.stride
        if tick:
            continue
        buf = np.concatenate(window)
        t0 = time.monotonic()
        scores = await loop.run_in_executor(predict_pool, model.predict, buf)
        ms = (time.monotonic() - t0) * 1000
        stats.scored += 1
        stats.avg_ms = 0.9 * stats.avg_ms + 0.1 * ms
        if stats.stride == 1 and stats.avg_ms > cfg.slow_ms:
            stats.stride = 2
        elif stats.stride == 2 and stats.avg_ms < cfg.fast_ms:
            stats.stride = 1
        if (
            state.get() != "IDLE"
        ):  # What if state changed while predict run in that case discard it.
            window.clear()
            continue
        score = float(scores[RESULT_KEY])
        now = time.monotonic()
        if score >= cfg.threshold and now - last_wake >= cfg.debounce_s:
            last_wake = now
            window.clear()
            on_wake(score, buf)
        elif (
            on_near_miss is not None
            and near_miss_min <= score < cfg.threshold
            and now - last_near_miss >= near_miss_interval
        ):
            last_near_miss = now
            on_near_miss(score, buf)


def drain(queue, window=None):
    """Flush stale audio from `queue` and optional rolling `window`.

    Call after the wake cue, after the agent returns, after any answer, and
    always before the state returns to `IDLE`.
    """
    while not queue.empty():
        queue.get_nowait()
    if window is not None:
        window.clear()
