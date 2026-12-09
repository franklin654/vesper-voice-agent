"""Local closed-grammar recognizer (Vosk), phrase builder, and offline Whisper recognizer.

Layer:
    STT / Local Recognition. Builds the capped closed-grammar phrase list from
    Tier-1 intent templates and `EntityStore` names (`build_phrases`,
    `PhraseGrammarManager`), evaluates strict local acceptance
    (`evaluate_local_result`), and wraps Vosk (`VoskCommandRecognizer`) and
    `faster-whisper` (`OfflineOpenRecognizer`).

Boundaries:
    - Never rebuilds the phrase grammar mid-turn (`PhraseGrammarManager`
      defers rebuilds while `_in_turn` is `True`).
    - Never accepts `[unk]`, sub-floor word confidence, or non-Tier-1 text as
      a local hit.

Feature flags:
    - Gated by `features.local_stt`; configured via `[stt]` (`vosk_model`,
      `whisper_model`, `whisper_dir`, `confidence_floor`, `max_phrases`).

Concurrency:
    - CPU-bound Vosk and `faster-whisper` calls run on dedicated 1-thread
      executors (`local_stt_pool`, `whisper_pool`) off the `asyncio` loop.

Invariants:
    - `build_phrases()` always appends `UNK_TOKEN = "[unk]"` within
      `max_phrases` (default `800`).
    - Grammar rebuilds are debounced by `DEFAULT_REBUILD_DEBOUNCE_S = 60.0` s.

Failure modes:
    - Missing Vosk model raises `FileNotFoundError` at construction.
    - Missing `faster-whisper` model returns
      `SttResult(None, "offline_unavailable", source="offline")`.

Side effects:
    - Loads Vosk and `faster-whisper` models from disk (or downloads Whisper
      weights if absent).

References:
    - Phase 2 Guide v2.0.6 (§10.2), ADR 0006 (Part 2).
"""

import asyncio
import hashlib
import inspect
import json
import logging
import re
import time
from collections.abc import Awaitable, Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from ..router.intents import CompiledIntent
from ..router.normalize import normalize
from ..router.slots import SlotSpec
from .base import SttResult

log = logging.getLogger(__name__)

UNK_TOKEN = "[unk]"
DEFAULT_MAX_PHRASES = 800
DEFAULT_CONFIDENCE_FLOOR = 0.7
DEFAULT_REBUILD_DEBOUNCE_S = 60.0

_COMMON_PERCENTS = (
    "ten percent",
    "twenty five percent",
    "fifty percent",
    "seventy five percent",
    "one hundred percent",
)
_COMMON_DURATIONS = (
    "one minute",
    "five minutes",
    "ten minutes",
    "fifteen minutes",
    "thirty seconds",
)
_COMMON_ORDINALS = ("number one", "number two", "number three", "the second one")
_COMMON_NUMBERS = ("one", "two", "three", "five", "ten")

local_stt_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="local-stt")
whisper_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="whisper")


def _expand_literal_template(template: str) -> list[str]:
    """Expand `(a|b)` choices and `[opt]` optional groups into clean phrase variants."""
    s = template.strip().lower()
    variants = [s]
    # Expand (a|b) groups
    while True:
        m = re.search(r"\(([^)]+)\)", variants[0])
        if not m:
            break
        next_vars: list[str] = []
        for v in variants:
            mv = re.search(r"\(([^)]+)\)", v)
            if not mv:
                next_vars.append(v)
                continue
            for alt in (a.strip() for a in mv.group(1).split("|") if a.strip()):
                next_vars.append(v[: mv.start()] + alt + v[mv.end() :])
        variants = next_vars

    # Include both with-optional and without-optional variants (first optional group)
    out: list[str] = []
    for v in variants:
        with_opt = re.sub(r"\[([^\]]+)\]", r"\1", v)
        without_opt = re.sub(r"\[[^\]]+\]", "", v)
        for cand in (without_opt, with_opt):
            clean = re.sub(r"\s+", " ", cand.replace("-", " ")).strip()
            if clean:
                out.append(clean)
    return list(dict.fromkeys(out))


def _slot_expansions(
    spec: SlotSpec, entity_names: Callable[[str, int], list[str]] | None, limit: int
) -> list[str]:
    st = spec.type
    if st == "enum":
        return [
            re.sub(r"\s+", " ", v.lower().replace("-", " ")).strip()
            for v in spec.values[:12]
        ]
    if st == "percent":
        return list(_COMMON_PERCENTS)
    if st == "duration":
        return list(_COMMON_DURATIONS)
    if st == "ordinal":
        return list(_COMMON_ORDINALS)
    if st == "number":
        return list(_COMMON_NUMBERS)
    if st in ("app", "file", "file_write", "folder", "track"):
        if entity_names is None:
            return []
        kind = "file" if st == "file_write" else st
        raw_names = entity_names(kind, limit)
        cleaned = [re.sub(r"[^a-z0-9\s]", " ", n.lower()).strip() for n in raw_names]
        cleaned = [re.sub(r"\s+", " ", n) for n in cleaned if n]
        # For file_write also include working-set ordinals/pronouns
        if st == "file_write":
            cleaned = list(_COMMON_ORDINALS) + ["it", "that"] + cleaned
        return list(dict.fromkeys(cleaned))[:limit]
    # Free text / URL / expression / live windows stay out of closed grammar
    return []


def build_phrases(
    intents: Sequence[CompiledIntent],
    *,
    entity_names: Callable[[str, int], list[str]] | None = None,
    max_phrases: int = DEFAULT_MAX_PHRASES,
    per_entity_limit: int = 30,
) -> list[str]:
    """Build capped closed-grammar phrase list from Tier-1 templates + index names + `[unk]`."""
    fixed: list[str] = []
    slotted_single: list[str] = []
    slotted_multi: list[str] = []

    for intent in intents:
        for ex in intent.definition.examples:
            variants = _expand_literal_template(ex)
            slot_names = list(
                dict.fromkeys(re.findall(r"\{([a-zA-Z_][a-zA-Z0-9_]*)\}", ex))
            )
            if not slot_names:
                fixed.extend(variants)
                continue
            # Only expand single-slot templates (or 2-slot with small enums/ordinals) to avoid combinatorial blowup
            if len(slot_names) > 2:
                continue
            if len(slot_names) == 1:
                sname = slot_names[0]
                spec = intent.slots.get(sname)
                if spec is None:
                    continue
                vals = _slot_expansions(spec, entity_names, per_entity_limit)
                if not vals:
                    continue
                for v in variants[:2]:
                    for val in vals:
                        slotted_single.append(
                            re.sub(r"\s+", " ", v.replace(f"{{{sname}}}", val)).strip()
                        )
            else:
                s1, s2 = slot_names
                sp1, sp2 = intent.slots.get(s1), intent.slots.get(s2)
                if sp1 is None or sp2 is None:
                    continue
                v1 = _slot_expansions(sp1, entity_names, 8)[:8]
                v2 = _slot_expansions(sp2, entity_names, 8)[:8]
                if not v1 or not v2:
                    continue
                base = variants[0]
                for a in v1:
                    for b in v2:
                        slotted_multi.append(
                            re.sub(
                                r"\s+",
                                " ",
                                base.replace(f"{{{s1}}}", a).replace(f"{{{s2}}}", b),
                            ).strip()
                        )

    # Also include prompt vocab words so voice confirmations/selections work offline
    prompt_words = [
        "yes",
        "no",
        "cancel",
        "none",
        "number one",
        "number two",
        "number three",
        "number four",
        "number five",
        "one",
        "two",
        "three",
        "the first one",
        "the second one",
        "the last one",
    ]
    ordered = list(dict.fromkeys(fixed + prompt_words + slotted_single + slotted_multi))
    cap = max(1, max_phrases - 1)  # reserve 1 slot for [unk]
    trimmed = [p for p in ordered if p and p != UNK_TOKEN][:cap]
    trimmed.append(UNK_TOKEN)
    return trimmed


class PhraseGrammarManager:
    """Manages debounced closed-grammar phrase rebuilds (never mid-turn)."""

    def __init__(
        self,
        intents: Sequence[CompiledIntent],
        *,
        entity_names: Callable[[str, int], list[str]] | None = None,
        max_phrases: int = DEFAULT_MAX_PHRASES,
        debounce_s: float = DEFAULT_REBUILD_DEBOUNCE_S,
        clock: Callable[[], float] | None = None,
    ) -> None:
        """Initialise the grammar manager and perform an initial phrase build."""
        self._intents = list(intents)
        self._entity_names = entity_names
        self._max_phrases = max_phrases
        self._debounce_s = debounce_s
        self._clock = clock or time.monotonic
        self._phrases: list[str] = []
        self._digest: str = ""
        self._last_rebuild_ts: float = -1e9
        self._last_rebuild_ms: float = 0.0
        self._in_turn = False
        self._dirty = False
        self.rebuild(force=True)

    @property
    def phrases(self) -> list[str]:
        """Return a copy of the current closed-grammar phrase list."""
        return list(self._phrases)

    @property
    def last_rebuild_ms(self) -> float:
        """Return duration of the most recent phrase rebuild in milliseconds."""
        return self._last_rebuild_ms

    def set_in_turn(self, active: bool) -> None:
        """Mark whether an utterance is active; flushes deferred rebuilds when `active=False`."""
        self._in_turn = active
        if not active and self._dirty:
            self.maybe_rebuild()

    def mark_dirty(self) -> None:
        """Flag that entity names changed and rebuild if idle and outside debounce window."""
        self._dirty = True
        if not self._in_turn:
            self.maybe_rebuild()

    def maybe_rebuild(self) -> bool:
        """Rebuild phrases if not in a turn and `debounce_s` has elapsed since last rebuild."""
        if self._in_turn:
            self._dirty = True
            return False
        now = self._clock()
        if (now - self._last_rebuild_ts) < self._debounce_s:
            self._dirty = True
            return False
        return self.rebuild(force=False)

    def rebuild(self, *, force: bool = False) -> bool:
        """Recompute phrases and swap them in if the SHA-256 digest changed (or `force=True`)."""
        t0 = time.perf_counter()
        new_phrases = build_phrases(
            self._intents,
            entity_names=self._entity_names,
            max_phrases=self._max_phrases,
        )
        digest = hashlib.sha256(json.dumps(new_phrases).encode("utf-8")).hexdigest()
        self._last_rebuild_ms = (time.perf_counter() - t0) * 1000.0
        self._last_rebuild_ts = self._clock()
        self._dirty = False
        if not force and digest == self._digest:
            return False
        self._phrases = new_phrases
        self._digest = digest
        return True


@dataclass(frozen=True)
class WordConfidence:
    """Single recognised word and its Vosk confidence score in `[0.0, 1.0]`."""

    word: str
    conf: float


@dataclass(frozen=True)
class LocalDecision:
    """Acceptance decision returned by `evaluate_local_result()`."""

    accepted: bool
    text: str | None
    raw_text: str
    min_conf: float
    reason: (
        str  # accepted | empty | unk | low_confidence | no_tier1_match | unavailable
    )


Tier1CheckFn = Callable[[str], Awaitable[bool] | bool]


async def evaluate_local_result(
    text: str,
    words: Sequence[WordConfidence],
    *,
    confidence_floor: float = DEFAULT_CONFIDENCE_FLOOR,
    tier1_matches: Tier1CheckFn | None = None,
) -> LocalDecision:
    """Apply Guide §10.2 strict acceptance rule: no [unk], every word >= floor, Tier-1 slot match."""
    raw = text.strip()
    if not raw:
        return LocalDecision(False, None, "", 0.0, "empty")
    if UNK_TOKEN in raw.lower() or any(w.word.lower() == UNK_TOKEN for w in words):
        return LocalDecision(False, None, raw, 0.0, "unk")
    if words:
        min_conf = min(w.conf for w in words)
        if min_conf < confidence_floor:
            return LocalDecision(False, None, raw, min_conf, "low_confidence")
    else:
        min_conf = 0.0
        if confidence_floor > 0:
            return LocalDecision(False, None, raw, 0.0, "low_confidence")

    norm = normalize(raw)
    if not norm:
        return LocalDecision(False, None, raw, min_conf, "empty")

    if tier1_matches is not None:
        ok = tier1_matches(norm)
        if inspect.isawaitable(ok):
            ok = await ok
        if not ok:
            return LocalDecision(False, None, raw, min_conf, "no_tier1_match")

    return LocalDecision(True, raw, raw, min_conf, "accepted")


class LocalCommandSession(Protocol):
    """Per-utterance streaming interface for a local closed-grammar recognizer."""

    def accept_pcm(self, pcm_bytes: bytes) -> str:
        """Feed 16 kHz int16 PCM bytes and return the latest partial hypothesis."""
        ...

    def finalize(self) -> tuple[str, list[WordConfidence]]:
        """Finalise the utterance and return `(text, word_confidences)`."""
        ...


class LocalCommandRecognizer(Protocol):
    """Factory protocol creating per-utterance `LocalCommandSession` instances."""

    def start_session(self) -> LocalCommandSession:
        """Create a fresh recognizer session with the current phrase grammar."""
        ...


class _VoskSession:
    def __init__(self, rec: Any) -> None:
        self._rec = rec
        self._texts: list[str] = []
        self._words: list[WordConfidence] = []

    def _absorb(self, payload_json: str) -> str:
        data = json.loads(payload_json or "{}")
        text = str(data.get("text", "")).strip()
        if text:
            self._texts.append(text)
        for w in data.get("result") or []:
            self._words.append(
                WordConfidence(
                    word=str(w.get("word", "")), conf=float(w.get("conf", 0.0))
                )
            )
        return text

    def accept_pcm(self, pcm_bytes: bytes) -> str:
        if self._rec.AcceptWaveform(pcm_bytes):
            self._absorb(self._rec.Result())
            return " ".join(self._texts)
        partial = json.loads(self._rec.PartialResult() or "{}")
        cur = str(partial.get("partial", "")).strip()
        if self._texts and cur:
            return f"{' '.join(self._texts)} {cur}"
        return cur or " ".join(self._texts)

    def finalize(self) -> tuple[str, list[WordConfidence]]:
        self._absorb(self._rec.FinalResult())
        return " ".join(self._texts).strip(), list(self._words)


class VoskCommandRecognizer:
    """Closed-grammar Vosk recognizer with word-level confidence enabled."""

    def __init__(
        self,
        model_dir: Path | str,
        grammar: PhraseGrammarManager,
        *,
        sample_rate: int = 16000,
    ) -> None:
        """Load a Vosk model from `model_dir` bound to `grammar` at `sample_rate` Hz."""
        import vosk

        vosk.SetLogLevel(-1)
        p = Path(model_dir).expanduser()
        if not p.exists():
            raise FileNotFoundError(f"Vosk model directory not found: {p}")
        self._vosk = vosk
        self._model = vosk.Model(str(p))
        self._grammar = grammar
        self._sample_rate = sample_rate

    def start_session(self) -> _VoskSession:
        """Create a `KaldiRecognizer` constrained to `self._grammar.phrases` with word scores."""
        phrases_json = json.dumps(self._grammar.phrases)
        rec = self._vosk.KaldiRecognizer(self._model, self._sample_rate, phrases_json)
        rec.SetWords(True)
        return _VoskSession(rec)


class OpenRecognizer(Protocol):
    """Protocol for offline open-vocabulary transcription of buffered PCM."""

    async def transcribe_pcm(self, pcm_bytes: bytes) -> SttResult:
        """Transcribe a complete 16 kHz mono int16 PCM buffer."""
        ...


class OfflineOpenRecognizer:
    """Offline open-speech recognizer backed by `faster-whisper` (int8 CPU)."""

    def __init__(
        self,
        model_size_or_path: str = "base",
        *,
        download_root: Path | str | None = None,
        compute_type: str = "int8",
        cpu_threads: int = 2,
    ) -> None:
        """Configure lazy `faster-whisper` loading on CPU (`int8`, `cpu_threads=2`)."""
        self.model_size_or_path = model_size_or_path
        self.download_root = (
            str(Path(download_root).expanduser()) if download_root is not None else None
        )
        self.compute_type = compute_type
        self.cpu_threads = cpu_threads
        self._model: Any = None
        self._load_error: str | None = None

    def _ensure_loaded(self) -> Any:
        if self._model is not None:
            return self._model
        if self._load_error is not None:
            return None
        try:
            from faster_whisper import WhisperModel

            self._model = WhisperModel(
                self.model_size_or_path,
                device="cpu",
                compute_type=self.compute_type,
                cpu_threads=self.cpu_threads,
                download_root=self.download_root,
                local_files_only=False,
            )
            return self._model
        except Exception as exc:  # noqa: BLE001
            self._load_error = str(exc)
            log.warning("faster-whisper unavailable: %r", exc)
            return None

    def _transcribe_sync(self, pcm_bytes: bytes) -> SttResult:
        model = self._ensure_loaded()
        if model is None:
            return SttResult(
                None,
                "offline_unavailable",
                source="offline",
            )
        arr = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32)
        if arr.size == 0:
            return SttResult(None, "no_speech", source="offline")
        peak = float(np.max(np.abs(arr)))
        if 0.0 < peak < 4000.0:
            arr = np.clip(arr * (16000.0 / peak), -32768.0, 32767.0)
        arr = arr / 32768.0
        segments, _info = model.transcribe(arr, beam_size=1, language="en")
        text = " ".join(
            seg.text.strip() for seg in segments if seg.text.strip()
        ).strip()
        return SttResult(
            text or None, "final" if text else "no_speech", source="offline"
        )

    async def transcribe_pcm(self, pcm_bytes: bytes) -> SttResult:
        """Transcribe 16 kHz mono int16 `pcm_bytes` on `whisper_pool`."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            whisper_pool, lambda: self._transcribe_sync(pcm_bytes)
        )
