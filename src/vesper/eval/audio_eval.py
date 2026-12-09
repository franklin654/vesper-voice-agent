"""Recorded-WAV audio evaluation runner (`make eval-audio`) for Step 10 local-first STT.

Layer:
    Eval / Audio. Streams recorded 16 kHz mono int16 WAV fixtures from
    `fixtures/manifest.jsonl` through `HybridStt` (VAD + closed-grammar Vosk
    + `FakeCloudStt`) into `Tier1Router` to measure local hit rate, cloud
    fallbacks, and wrong-action count without live network or microphone I/O.

Boundaries:
    - Offline fixture evaluator only; never opens microphone hardware or
      connects to Sarvam AI.

Feature flags:
    - Selects `SileroVad` or `WebRtcVad` from `--vad` or `cfg.stt.vad`.

Concurrency:
    - Async per-fixture evaluation on the caller's `asyncio` event loop.

Invariants:
    - Pads each WAV with 480 ms of trailing silence so VAD hangover fires
      cleanly at clip end.

Failure modes:
    - Missing manifest file prints to `stderr` and exits `1`.

Side effects:
    - Reads WAV fixtures and local VAD/Vosk models from disk and creates a
      temporary SQLite DB cleaned up in `finally`.

References:
    - Phase 2 Guide v2.0.6 (§10.5), ADR 0006 (Part 2).
"""

import argparse
import asyncio
import json
import statistics
import sys
import time
import wave
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..backends.base import Win
from ..backends.fake import FakeWindowManager
from ..backends.select import select_backend
from ..bus import EventBus
from ..config import Config, load_config
from ..db import Db
from ..files.workingset import WorkingSet
from ..handlers.audit import AuditLog
from ..handlers.dispatcher import Dispatcher
from ..handlers.files import register_file_handlers, register_undo_handler
from ..handlers.placeholders import register_placeholders
from ..handlers.registry import Registry
from ..handlers.reminders import register_reminder_handlers
from ..handlers.session import register_session_handlers
from ..handlers.system import (
    register_calc_handlers,
    register_system_handlers,
    register_time_handlers,
)
from ..handlers.undo import UndoLog
from ..handlers.windows import (
    register_window_handlers,
    register_window_slot_resolver,
)
from ..index.apps import AppIndex
from ..index.base import Entity
from ..index.bookmarks import BookmarkIndex
from ..index.files import FileIndex
from ..index.music import MusicIndex
from ..index.recents import RecentIndex
from ..index.store import EntityStore
from ..prompts import Prompts
from ..router.intents import COMMAND_SESSION_INTENT_FILES, load_intents
from ..router.normalize import normalize
from ..router.slots import Unresolved, default_slot_registry
from ..router.tier1 import MIN_LITERAL_MARGIN, Tier1Router
from ..sched.prefs import Prefs
from ..sched.runner import JobRunner
from ..sched.store import JobStore
from ..session_ids import SessionIds
from ..state import StateMachine
from ..stt.base import SttResult
from ..stt.hybrid import HybridStt
from ..stt.local import PhraseGrammarManager, VoskCommandRecognizer
from ..stt.sarvam import FRAME_SAMPLES
from ..stt.vad import SileroVad, WebRtcVad
from ..trace import Trace


class FakeCloudStt:
    """Replays pre-recorded cloud transcript when local recognizer misses."""

    def __init__(self, transcript: str | None) -> None:
        """Initialise the fake cloud STT returning `transcript` on replay."""
        self._transcript = transcript
        self.replayed_frames: list[bytes] = []

    async def open_early(self, *, trace: Any = None) -> None:
        """Return `None` (no live socket opened in offline audio evals)."""
        return None  # noqa: RET501

    async def replay_and_finish(
        self, buffered_frames: list[bytes], *_args: Any, **_kwargs: Any
    ) -> SttResult:
        """Record `buffered_frames` and return the pre-recorded `SttResult`."""
        self.replayed_frames = list(buffered_frames)
        return SttResult(
            self._transcript,
            "final" if self._transcript else "no_speech",
            source="cloud",
        )


@dataclass
class AudioEvalSummary:
    """Aggregate local-hit, cloud-fallback, routing, wrong-action, and latency stats."""

    total: int
    available: int
    local_hits: int
    cloud_fallbacks: int
    routed_ok: int
    wrong_actions: int
    by_category: dict[str, dict[str, int]]
    local_post_vad_p50_ms: float = 0.0
    local_post_vad_p95_ms: float = 0.0


async def _dry_tier1_intent(router: Tier1Router, text: str) -> str | None:
    """Resolve the winning Tier-1 intent id without opening interactive prompts."""
    norm = normalize(text)
    if not norm:
        return None
    viable: list[tuple[int, str]] = []
    for intent in router.intents:
        best_len = -1
        best_groups: dict[str, str] | None = None
        for ex in intent.examples:
            m = ex.pattern.match(norm)
            if m is not None and ex.literal_len > best_len:
                best_len = ex.literal_len
                best_groups = m.groupdict()
        if best_groups is None:
            continue
        ok = True
        for slot_name, raw_val in best_groups.items():
            outcome = await router.slots.resolve(raw_val, intent.slots[slot_name])
            if isinstance(outcome, Unresolved):
                ok = False
                break
        if ok:
            viable.append((best_len, intent.definition.id))
    if not viable:
        return None
    viable.sort(key=lambda x: x[0], reverse=True)
    if len(viable) > 1 and viable[0][0] - viable[1][0] < MIN_LITERAL_MARGIN:
        return None
    return viable[0][1]


def load_wav_frames(path: Path, frame_samples: int = FRAME_SAMPLES) -> list[bytes]:
    """Read a 16 kHz mono int16 WAV into 80 ms PCM frames + 400 ms trailing silence."""
    with wave.open(str(path), "rb") as wf:
        assert wf.getframerate() == 16000, f"Expected 16 kHz WAV: {path}"
        assert wf.getnchannels() == 1, f"Expected mono WAV: {path}"
        assert wf.getsampwidth() == 2, f"Expected 16-bit PCM WAV: {path}"
        raw = wf.readframes(wf.getnframes())
    arr = np.frombuffer(raw, dtype=np.int16)
    # Pad with 480 ms silence so VAD hangover fires cleanly at end of clip
    pad = np.zeros(frame_samples * 6, dtype=np.int16)
    full = np.concatenate((arr, pad))
    frames: list[bytes] = []
    for i in range(0, len(full), frame_samples):
        chunk = full[i : i + frame_samples]
        if len(chunk) < frame_samples:
            chunk = np.pad(chunk, (0, frame_samples - len(chunk)))
        frames.append(chunk.tobytes())
    return frames


async def run_audio_eval(
    manifest_path: Path,
    *,
    cfg: Config | None = None,
    vad_kind: str | None = None,
    vosk_model: str | None = None,
    confidence_floor: float | None = None,
) -> AudioEvalSummary:
    """Evaluate all available WAV entries in `manifest_path` and return an `AudioEvalSummary`."""
    cfg = cfg or load_config()
    entries = [
        json.loads(line)
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    fixtures_root = manifest_path.parent
    existing = [e for e in entries if (fixtures_root / e["file"]).exists()]
    if not existing:
        return AudioEvalSummary(
            total=len(entries),
            available=0,
            local_hits=0,
            cloud_fallbacks=0,
            routed_ok=0,
            wrong_actions=0,
            by_category={},
        )

    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        db = Db(tmp_path / "eval_audio.db")
        await db.open()
        try:
            bus = EventBus()
            sm = StateMachine(bus)
            prompts = Prompts(bus, sm)
            sessions = SessionIds()
            ws = WorkingSet()
            prefs = Prefs(db)
            job_store = JobStore(db)

            async def _noop(_j, _l):
                return None

            job_runner = JobRunner(job_store, bus, cfg.scheduler, notifier=_noop)
            recents = RecentIndex(db, roots=[], deny_paths=[], deny_names=[])
            docs = tmp_path / "Documents"
            reports = docs / "Reports"
            downloads = tmp_path / "Downloads"
            reports.mkdir(parents=True, exist_ok=True)
            downloads.mkdir(parents=True, exist_ok=True)
            (docs / "budget-2025.xlsx").write_text("x", encoding="utf-8")
            (docs / "budget-2026.xlsx").write_text("x", encoding="utf-8")
            (docs / "resume.pdf").write_text("x", encoding="utf-8")

            apps = AppIndex(app_dirs=[])
            seeded_apps = [
                Entity(
                    "app:firefox",
                    "app",
                    "Firefox",
                    ["browser", "web browser"],
                    None,
                    {},
                ),
                Entity(
                    "app:dolphin",
                    "app",
                    "Dolphin",
                    ["file manager", "files"],
                    None,
                    {},
                ),
                Entity("app:konsole", "app", "Konsole", ["terminal"], None, {}),
                Entity("app:kate", "app", "Kate", ["text editor"], None, {}),
                Entity(
                    "app:systemsettings",
                    "app",
                    "System Settings",
                    ["settings"],
                    None,
                    {},
                ),
            ]
            apps._entities = {ent.id: ent for ent in seeded_apps}
            files = FileIndex(
                db,
                roots=[str(docs), str(downloads)],
                deny_paths=[],
                deny_names=[],
            )
            await files.refresh(full=True)
            store = EntityStore(
                apps=apps,
                files=files,
                music=MusicIndex(
                    music_dirs=[],
                    video_dirs=[],
                    allowed_roots=[],
                    deny_paths=[],
                    deny_names=[],
                ),
                bookmarks=BookmarkIndex(enabled=False),
                recents=recents,
            )
            _d, backends = select_backend(
                env_desktop="KDE",
                windows=FakeWindowManager(
                    [
                        Win(id="w1", title="Kate", app="kate", active=False),
                        Win(id="w2", title="Firefox", app="firefox", active=True),
                    ]
                ),
            )
            reg = Registry()
            undo = UndoLog(db)
            disp = Dispatcher(reg, prompts, bus, AuditLog(db), undo)
            register_time_handlers(reg)
            register_calc_handlers(reg)
            register_placeholders(reg, skip_search_files=True, skip_set_reminder=True)
            register_session_handlers(reg, sessions)
            register_system_handlers(reg, backends, store, cfg)
            register_window_handlers(reg, backends)
            register_file_handlers(reg, store, ws, cfg, backends)
            register_undo_handler(reg, disp, undo)
            register_reminder_handlers(reg, prefs, job_store, job_runner)
            sreg = default_slot_registry()
            store.register_slot_resolvers(sreg, working_set=ws, cfg=cfg)
            register_window_slot_resolver(sreg, backends)
            intents = load_intents(
                None, reg, sreg, skip_files=COMMAND_SESSION_INTENT_FILES
            )
            router = Tier1Router(intents, sreg, prompts, bus)

            kind = vad_kind or cfg.stt.vad
            if kind == "silero" and Path(cfg.stt.silero_model).exists():
                vad: Any = SileroVad(
                    cfg.stt.silero_model, hangover_ms=cfg.stt.hangover_ms
                )
            else:
                vad = WebRtcVad(hangover_ms=cfg.stt.hangover_ms)

            grammar = PhraseGrammarManager(
                intents, entity_names=store.names, max_phrases=cfg.stt.max_phrases
            )
            local_rec = VoskCommandRecognizer(vosk_model or cfg.stt.vosk_model, grammar)
            floor = (
                confidence_floor
                if confidence_floor is not None
                else cfg.stt.confidence_floor
            )

            local_hits = 0
            cloud_fallbacks = 0
            routed_ok = 0
            wrong_actions = 0
            by_cat: dict[str, Counter[str]] = {}
            local_post_vad_ms: list[float] = []

            for entry in existing:
                cat = entry.get("category", "other")
                by_cat.setdefault(cat, Counter())
                wav_path = fixtures_root / entry["file"]
                gold_text = entry.get("expected_en") or entry["text"]
                gold_intent = await _dry_tier1_intent(router, gold_text)

                fake_cloud = FakeCloudStt(gold_text)
                hybrid = HybridStt(
                    cfg,
                    vad=vad,
                    local=local_rec,
                    cloud=fake_cloud,
                    bus=bus,
                    tier1_matches=router.matches_resolved,
                    confidence_floor=floor,
                )
                q: asyncio.Queue[bytes] = asyncio.Queue()
                for fr in load_wav_frames(wav_path):
                    q.put_nowait(fr)
                tr = Trace(entry["id"], source="eval")
                res = await hybrid.transcribe(
                    q, lambda *_a, **_kw: None, no_speech_s=0.1, trace=tr
                )
                t_route0 = time.perf_counter()
                got_intent = (
                    await _dry_tier1_intent(router, res.text) if res.text else None
                )
                route_ms = (time.perf_counter() - t_route0) * 1000.0
                if res.source == "local":
                    local_hits += 1
                    by_cat[cat]["local_hit"] += 1
                    if "speech_end" in tr.marks and "local_final" in tr.marks:
                        local_post_vad_ms.append(
                            float(tr.marks["local_final"] - tr.marks["speech_end"])
                            + route_ms
                        )
                else:
                    cloud_fallbacks += 1
                    by_cat[cat]["cloud"] += 1

                if got_intent == gold_intent:
                    routed_ok += 1
                    by_cat[cat]["ok"] += 1
                elif got_intent is not None:
                    wrong_actions += 1
                    by_cat[cat]["wrong"] += 1

            local_post_vad_ms.sort()
            p50 = statistics.median(local_post_vad_ms) if local_post_vad_ms else 0.0
            p95 = (
                local_post_vad_ms[
                    min(len(local_post_vad_ms) - 1, int(0.95 * len(local_post_vad_ms)))
                ]
                if local_post_vad_ms
                else 0.0
            )
            return AudioEvalSummary(
                total=len(entries),
                available=len(existing),
                local_hits=local_hits,
                cloud_fallbacks=cloud_fallbacks,
                routed_ok=routed_ok,
                wrong_actions=wrong_actions,
                by_category={k: dict(v) for k, v in by_cat.items()},
                local_post_vad_p50_ms=p50,
                local_post_vad_p95_ms=p95,
            )
        finally:
            await db.close()


def main(argv: list[str] | None = None) -> int:
    """Parse CLI flags (`--manifest`, `--vad`, `--vosk-model`, `--floor`) and run the audio eval."""
    ap = argparse.ArgumentParser(description="Run Phase 2 Step 10 audio fixture eval")
    ap.add_argument("--manifest", type=Path, default=Path("fixtures/manifest.jsonl"))
    ap.add_argument("--vad", choices=["silero", "webrtc"], default=None)
    ap.add_argument("--vosk-model", default=None)
    ap.add_argument("--floor", type=float, default=None)
    args = ap.parse_args(argv)

    if not args.manifest.exists():
        print(f"Manifest not found: {args.manifest}", file=sys.stderr)
        return 1

    summary = asyncio.run(
        run_audio_eval(
            args.manifest,
            vad_kind=args.vad,
            vosk_model=args.vosk_model,
            confidence_floor=args.floor,
        )
    )
    if summary.available == 0:
        print(
            f"SKIP eval-audio: 0/{summary.total} WAV fixtures present under "
            f"{args.manifest.parent / 'audio'} (copy fixtures/audio/ from dev PC to run)."
        )
        return 0

    pct = (summary.routed_ok / summary.available) * 100.0
    miss_rate = (summary.cloud_fallbacks / summary.available) * 100.0
    print(
        f"eval-audio: {summary.routed_ok}/{summary.available} ({pct:.1f}%) ok | "
        f"wrong_actions={summary.wrong_actions} | local_hits={summary.local_hits} | "
        f"cloud_miss_rate={miss_rate:.1f}% | "
        f"speech_end->routed p50={summary.local_post_vad_p50_ms:.1f}ms p95={summary.local_post_vad_p95_ms:.1f}ms"
    )
    for cat, counts in sorted(summary.by_category.items()):
        print(f"  {cat:12s} {counts}")
    return 1 if summary.wrong_actions > 0 or pct < 90.0 else 0


if __name__ == "__main__":
    sys.exit(main())
