"""Off-audio-path background thread logging wake detections and near-miss clips.

Layer:
    Audio / Observability. Persists `wake.jsonl` metadata and rolling capped
    16 kHz mono WAV clips under `wakeword.log_dir` (`~/.local/state/vesper/wake`)
    without blocking the audio or event-loop paths.

Boundaries:
    - Disk I/O runs strictly on its own daemon OS thread (`name="wakelog"`);
      `submit()` and `submit_near_miss()` are non-blocking.

Feature flags:
    - Configured via `wakeword.save_clips`, `wakeword.log_dir`, and
      `wakeword.max_clips` (default `300`).

Concurrency:
    - Dedicated daemon `threading.Thread` fed by a bounded `queue.Queue`
      (`maxsize=32`); drops excess items cleanly rather than blocking.

Invariants:
    - Trims `wake/` and `near_miss/` clip directories to at most `keep` WAV
      files on start-up and after each write.

Failure modes:
    - Disk write exceptions are logged and swallowed so the logger thread
      keeps running; full queue increments `self.dropped`.

Side effects:
    - Creates directories, appends `wake.jsonl`, and writes/prunes WAV files.

References:
    - Design v2.0.6 (Wake word & diagnostics).
"""

import json
import logging
import queue
import threading
import wave
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger(__name__)
_STOP = object()


class WakeLogger(threading.Thread):
    """Off-audio-path writer for wake.jsonl records, wake clips, and near-miss clips."""

    def __init__(self, log_dir: Path, keep: int = 300, maxsize: int = 32):
        """Initialise the background writer thread for `log_dir` keeping at most `keep` WAVs per folder."""
        super().__init__(daemon=True, name="wakelog")
        self.dir = Path(log_dir)
        self.keep = keep
        self.wake_dir = self.dir / "wake"
        self.near_miss_dir = self.dir / "near_miss"
        self.wake_dir.mkdir(parents=True, exist_ok=True)
        self.near_miss_dir.mkdir(parents=True, exist_ok=True)
        self.q: queue.Queue[Any] = queue.Queue(maxsize=maxsize)
        self.dropped = 0
        self._seq = 0

    def submit(self, record: dict[str, Any], audio: np.ndarray | None) -> bool:
        """Queue a wake record and optional int16 audio clip. Never blocks."""
        try:
            self.q.put_nowait(("wake", dict(record), audio))
            return True
        except queue.Full:
            self.dropped += 1
            return False

    def submit_near_miss(self, score: float, audio: np.ndarray) -> bool:
        """Queue a near-miss int16 audio clip. Never blocks."""
        try:
            self.q.put_nowait(("near_miss", {"score": round(float(score), 3)}, audio))
            return True
        except queue.Full:
            self.dropped += 1
            return False

    def stop(self, timeout: float = 2.0) -> None:
        """Signal the writer thread to flush pending items and exit."""
        try:
            self.q.put(_STOP, timeout=0.5)
        except queue.Full:
            return
        if self.is_alive():
            self.join(timeout=timeout)

    def run(self) -> None:
        """Drain queued wake/near-miss writes on the background thread until `stop()`."""
        self._trim(self.wake_dir)
        self._trim(self.near_miss_dir)
        while True:
            item = self.q.get()
            if item is _STOP:
                return
            try:
                kind, record, audio = item
                if kind == "wake":
                    self._write_wake(record, audio)
                elif kind == "near_miss":
                    self._write_near_miss(record, audio)
            except Exception:
                log.exception("wake logger write failed")

    def _clip_name(self, folder: str, score: float) -> str:
        self._seq += 1
        stamp = datetime.now().astimezone().strftime("%Y%m%dT%H%M%S")
        return f"{folder}/{stamp}-{self._seq:04d}-{score:.2f}.wav"

    def _write_wav(self, rel_path: str, audio: np.ndarray) -> None:
        dest = self.dir / rel_path
        with wave.open(str(dest), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(np.asarray(audio, dtype=np.int16).tobytes())

    def _write_wake(self, record: dict[str, Any], audio: np.ndarray | None) -> None:
        if audio is not None:
            name = self._clip_name("wake", float(record.get("score", 0.0)))
            self._write_wav(name, audio)
            record["clip"] = name
        with (self.dir / "wake.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._trim(self.wake_dir)

    def _write_near_miss(self, record: dict[str, Any], audio: np.ndarray) -> None:
        name = self._clip_name("near_miss", float(record["score"]))
        self._write_wav(name, audio)
        self._trim(self.near_miss_dir)

    def _trim(self, folder: Path) -> None:
        clips = sorted(folder.glob("*.wav"))
        excess = max(0, len(clips) - self.keep)
        for old in clips[:excess]:
            old.unlink(missing_ok=True)
