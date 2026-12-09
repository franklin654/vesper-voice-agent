"""Tier-2 semantic router backed by local ONNX embeddings and SQLite vector cache.

Layer:
    Router (Tier 2). Catches natural paraphrases of eligible safe/reversible
    intents when Tier 1 misses, using L2-normalised cosine similarity from
    `OnnxEmbedder` (`Xenova/bge-small-en-v1.5` by default; ADR 0006) with a
    middle-band `"Did you mean?"` selection prompt and fall-through to Tier 3.

Boundaries:
    - Never uses `transformers` (only `tokenizers` + `onnxruntime` + `numpy`).
    - Never executes handlers directly; returns a `RouteDecision` to
      `CompositeBackend`.
    - Strictly excludes destructive/privileged intents and intents with
      free-text or entity slots (`is_tier2_eligible()`).

Feature flags:
    - Gated by `features.semantic_router` (and requires `features.router`).

Concurrency:
    - Runs ONNX embedding on the dedicated 1-thread `embed_pool` executor via
      `loop.run_in_executor` so inference never blocks the `asyncio` loop.
    - Uses `ort_options()` (`intra_op=1`, `inter_op=1`, spinning off) for
      near-zero idle CPU.

Invariants:
    - Direct accept requires `top.score >= accept` (configured via
      `router.accept`, default `0.89`) AND `margin >= min_margin` (`0.05`).
    - Middle band (`ask <= top.score < accept`, configured via `router.ask`,
      default `0.79`) opens a top-3 `select` prompt (`prompts.select_s`);
      scores below `ask` fall through to Tier 3.
    - Intent example embeddings are cached in `vesper.db` (`intent_embeddings`
      table keyed by `(model_id, text_hash)`).

Failure modes:
    - Missing ONNX model or `tokenizer.json` raises `FileNotFoundError` when
      constructing `OnnxEmbedder`.
    - Cancelled or timed-out middle-band prompts return a cancelled
      `RouteDecision`.

Side effects:
    - Loads ONNX model on CPU, reads/writes `intent_embeddings` in
      `vesper.db`, and emits `ROUTE_DECISION` events.

References:
    - Design v2.0.6 (Router), Phase 2 Guide v2.0.6 (§9), ADR 0006 (Part 1).
"""

import asyncio
import hashlib
import inspect
import logging
import re
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from ..bus import EventBus
from ..db import Db
from ..handlers.ctx import Turn
from ..ort import ort_options
from ..prompts import PromptAborted, Prompts
from ..protocol import route_decision
from .decision import RouteDecision
from .intents import CompiledIntent
from .normalize import normalize
from .slots import Resolved, SlotSpec, resolve_duration, resolve_ordinal

log = logging.getLogger(__name__)

TIER2_ALLOWED_RISKS = frozenset({"safe", "reversible"})
TIER2_TYPED_SLOTS = frozenset({"number", "percent", "duration", "ordinal", "enum"})
MIN_SCORE_MARGIN = 0.05

_PERCENT_EXTRACT_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(?:%|percent)\b", re.IGNORECASE)
_TO_NUMBER_RE = re.compile(r"\b(?:to|at)\s+(\d+(?:\.\d+)?)\b", re.IGNORECASE)
_NUMBER_EXTRACT_RE = re.compile(r"\b(\d+(?:\.\d+)?)\b")
_DURATION_EXTRACT_RE = re.compile(
    r"\b((?:(?:\d+(?:\.\d+)?|a|an)\s*(?:hours?|hrs?|h|minutes?|mins?|m|seconds?|secs?|s)"
    r"(?:\s+and\s+a\s+half)?(?:\s+and\s+|\s+)?)+)\b",
    re.IGNORECASE,
)

# Dedicated 1-thread executor so ONNX inference never blocks the asyncio event loop.
embed_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="embed")


@dataclass(frozen=True)
class ModelSpec:
    """Pooling, prefix, and token-length specification for an embedding model."""

    name: str
    pooling: str  # "mean" | "cls"
    query_prefix: str = ""
    passage_prefix: str = ""
    max_length: int = 128


MODEL_SPECS: dict[str, ModelSpec] = {
    "all-MiniLM-L6-v2": ModelSpec(
        name="all-MiniLM-L6-v2",
        pooling="mean",
        query_prefix="",
        passage_prefix="",
    ),
    "bge-small-en-v1.5": ModelSpec(
        name="bge-small-en-v1.5",
        pooling="cls",
        query_prefix="",
        passage_prefix="",
    ),
    "multilingual-e5-small": ModelSpec(
        name="multilingual-e5-small",
        pooling="mean",
        query_prefix="query: ",
        passage_prefix="passage: ",
    ),
}


def spec_for_model_path(model_dir: Path | str) -> ModelSpec:
    """Infer ModelSpec from directory name, defaulting to mean pooling with no prefix."""
    p = Path(model_dir)
    low = str(p).lower()
    if "bge-small" in low or "bge" in low:
        return MODEL_SPECS["bge-small-en-v1.5"]
    if "e5" in low:
        return MODEL_SPECS["multilingual-e5-small"]
    return MODEL_SPECS["all-MiniLM-L6-v2"]


class Embedder(Protocol):
    """Protocol for synchronous L2-normalised text embedding backends."""

    @property
    def model_id(self) -> str:
        """Stable cache key identifying the model architecture and weights."""
        ...

    def embed_texts(self, texts: list[str], *, is_query: bool = False) -> np.ndarray:
        """Return L2-normalized `(len(texts), dim)` float32 embedding matrix."""
        ...


class OnnxEmbedder:
    """CPU ONNX Runtime text embedder using `tokenizers` + `numpy` (no `transformers`)."""

    def __init__(
        self,
        model_dir: Path | str,
        *,
        spec: ModelSpec | None = None,
    ) -> None:
        """Load `tokenizer.json` and ONNX model from `model_dir` using `ort_options()`.

        Raises:
            FileNotFoundError: If `tokenizer.json` or any `.onnx` file is
                missing under `model_dir`.
        """
        from onnxruntime import InferenceSession
        from tokenizers import Tokenizer

        self.model_dir = Path(model_dir).expanduser()
        self.spec = spec or spec_for_model_path(self.model_dir)

        onnx_path = self._find_onnx(self.model_dir)
        tok_path = self.model_dir / "tokenizer.json"
        if not tok_path.exists():
            raise FileNotFoundError(f"tokenizer.json not found in {self.model_dir}")

        self._model_id = f"{self.spec.name}:{onnx_path.name}"
        self._tokenizer = Tokenizer.from_file(str(tok_path))
        self._tokenizer.enable_truncation(max_length=self.spec.max_length)
        self._tokenizer.enable_padding(length=None)
        self._ort_session = InferenceSession(
            str(onnx_path),
            sess_options=ort_options(),
            providers=["CPUExecutionProvider"],
        )
        self._input_names = {inp.name for inp in self._ort_session.get_inputs()}

    @staticmethod
    def _find_onnx(model_dir: Path) -> Path:
        for rel in (
            "model_quantized.onnx",
            "onnx/model_quantized.onnx",
            "model.onnx",
            "onnx/model.onnx",
        ):
            cand = model_dir / rel
            if cand.exists():
                return cand
        found = sorted(model_dir.rglob("*.onnx"))
        if found:
            return found[0]
        raise FileNotFoundError(f"No .onnx model file found under {model_dir}")

    @property
    def model_id(self) -> str:
        """Return `"<spec.name>:<onnx_filename>"` for SQLite cache keying."""
        return self._model_id

    def embed_texts(self, texts: list[str], *, is_query: bool = False) -> np.ndarray:
        """Encode `texts` into an L2-normalised `(len(texts), dim)` float32 matrix."""
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        prefix = self.spec.query_prefix if is_query else self.spec.passage_prefix
        prefixed = [f"{prefix}{t}" for t in texts] if prefix else list(texts)
        encs = self._tokenizer.encode_batch(prefixed)

        input_ids = np.array([e.ids for e in encs], dtype=np.int64)
        attention_mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
        feeds: dict[str, np.ndarray] = {}
        if "input_ids" in self._input_names:
            feeds["input_ids"] = input_ids
        if "attention_mask" in self._input_names:
            feeds["attention_mask"] = attention_mask
        if "token_type_ids" in self._input_names:
            feeds["token_type_ids"] = np.array(
                [e.type_ids for e in encs], dtype=np.int64
            )

        outputs = self._ort_session.run(None, feeds)
        hidden = np.asarray(outputs[0], dtype=np.float32)
        if hidden.ndim == 2:
            pooled = hidden
        elif self.spec.pooling == "cls":
            pooled = hidden[:, 0, :]
        else:
            mask = attention_mask[:, :, None].astype(np.float32)
            denom = np.clip(mask.sum(axis=1), a_min=1e-9, a_max=None)
            pooled = (hidden * mask).sum(axis=1) / denom

        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        return (pooled / np.clip(norms, a_min=1e-12, a_max=None)).astype(np.float32)


def is_tier2_eligible(intent: CompiledIntent) -> bool:
    """Strict Guide §9.1 eligibility: semantic=true, safe/reversible, typed slots only."""
    if not intent.definition.semantic:
        return False
    if intent.definition.risk not in TIER2_ALLOWED_RISKS:
        return False
    return all(spec.type in TIER2_TYPED_SLOTS for spec in intent.slots.values())


def _expand_template_for_embedding(
    template: str, slots: dict[str, SlotSpec]
) -> list[str]:
    """Turn an intent template with [opt]/(a|b)/{slot} into clean English phrase(s) for embedding."""
    s = template.strip().lower()
    # Expand (a|b) by keeping the first choice (plus variants if small)
    choices = [s]
    m_choice = re.search(r"\(([^)]+)\)", s)
    if m_choice:
        alts = [a.strip() for a in m_choice.group(1).split("|") if a.strip()]
        choices = [s[: m_choice.start()] + a + s[m_choice.end() :] for a in alts[:3]]

    out: list[str] = []
    for cand in choices:
        # Remove optional brackets keeping natural reading
        cleaned = re.sub(r"\[([^\]]+)\]", r"\1", cand)
        # Replace typed slots with natural representative tokens
        for sname, spec in slots.items():
            placeholder = f"{{{sname}}}"
            if placeholder not in cleaned:
                continue
            if spec.type == "percent":
                cleaned = re.sub(
                    rf"{re.escape(placeholder)}\s+percent\b",
                    "50 percent",
                    cleaned,
                )
                cleaned = cleaned.replace(placeholder, "50 percent")
            elif spec.type == "duration":
                cleaned = cleaned.replace(placeholder, "5 minutes")
            elif spec.type == "number":
                cleaned = cleaned.replace(placeholder, "5")
            elif spec.type == "ordinal":
                cleaned = cleaned.replace(placeholder, "second")
            elif spec.type == "enum" and spec.values:
                # Expand up to 4 enum values for richer coverage
                for val in spec.values[:4]:
                    out.append(
                        re.sub(r"\s+", " ", cleaned.replace(placeholder, val)).strip()
                    )
                cleaned = ""
                break
        if cleaned:
            out.append(re.sub(r"\s+", " ", cleaned).strip())
    return [x for x in dict.fromkeys(out) if x]


def _human_intent_label(intent: CompiledIntent) -> str:
    """Readable phrase shown in a Tier-2 middle-band `select` prompt."""
    for ex in intent.definition.examples:
        phrases = _expand_template_for_embedding(ex, intent.slots)
        if phrases:
            return phrases[0]
    return intent.definition.id.replace(".", " ")


def extract_typed_slots(
    norm_text: str, intent: CompiledIntent
) -> dict[str, Any] | None:
    """Deterministically extract typed slots for a Tier-2 candidate intent.

    Returns `None` if any required slot cannot be extracted cleanly.
    """
    extracted: dict[str, Any] = {}
    for slot_name, spec in intent.slots.items():
        val: Any = None
        if spec.type == "percent":
            m = _PERCENT_EXTRACT_RE.search(norm_text) or _TO_NUMBER_RE.search(norm_text)
            if m:
                num_s = m.group(1)
                val = float(num_s) if "." in num_s else int(num_s)
        elif spec.type == "duration":
            m = _DURATION_EXTRACT_RE.search(norm_text)
            if m:
                out = resolve_duration(m.group(1), spec)
                if isinstance(out, Resolved):
                    val = out.value
        elif spec.type == "number":
            m = _NUMBER_EXTRACT_RE.search(norm_text)
            if m:
                num_s = m.group(1)
                val = float(num_s) if "." in num_s else int(num_s)
        elif spec.type == "enum":
            # Longest allowed value first so "top left" matches before "left"
            for candidate in sorted(spec.values, key=len, reverse=True):
                if re.search(rf"\b{re.escape(candidate.lower())}\b", norm_text):
                    val = candidate
                    break
        elif spec.type == "ordinal":
            out = resolve_ordinal(norm_text, spec)
            if isinstance(out, Resolved):
                val = out.value

        if val is None:
            if not spec.optional:
                return None
        else:
            extracted[slot_name] = val
    return extracted


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]


@dataclass(frozen=True)
class SemanticMatch:
    """Single scored Tier-2 intent candidate with deterministically extracted slots."""

    intent: CompiledIntent
    score: float
    args: dict[str, Any]


class SemanticRouter:
    """Conservative Tier-2 semantic router with SQLite embedding cache and middle-band ask."""

    def __init__(
        self,
        intents: list[CompiledIntent],
        embedder: Embedder,
        prompts: Prompts,
        bus: EventBus,
        *,
        db: Db | None = None,
        accept: float = 0.80,
        ask: float = 0.60,
        min_margin: float = MIN_SCORE_MARGIN,
        select_s: float = 15.0,
        guards: dict[str, Callable[[], Awaitable[bool] | bool]] | None = None,
    ) -> None:
        """Initialise the semantic router with similarity thresholds and `select_s` (seconds).

        In production, `accept` and `ask` come from `router.accept` (`0.89`)
        and `router.ask` (`0.79`), and `select_s` from `prompts.select_s`.
        """
        self._eligible = [it for it in intents if is_tier2_eligible(it)]
        self.embedder = embedder
        self.prompts = prompts
        self.bus = bus
        self.db = db
        self.accept = accept
        self.ask = ask
        self.min_margin = min_margin
        self.select_s = select_s
        self.guards = dict(guards or {})

        self._ready = False
        self._matrix: np.ndarray | None = None
        self._row_intents: list[int] = []  # maps matrix row -> index in self._eligible
        self._embedded_misses = 0

    @property
    def ready(self) -> bool:
        """Return `True` once `build_index()` has populated the embedding matrix."""
        return self._ready

    @property
    def eligible_intents(self) -> list[CompiledIntent]:
        """Return a copy of the Tier-2-eligible `CompiledIntent` list."""
        return list(self._eligible)

    @property
    def last_embedded_count(self) -> int:
        """Number of uncached texts embedded in the latest `build_index()` call."""
        return self._embedded_misses

    async def build_index(self) -> int:
        """Embed all eligible intent examples (using SQLite cache) and mark Tier 2 ready."""
        pairs: list[tuple[int, str]] = []
        for idx, intent in enumerate(self._eligible):
            for ex in intent.definition.examples:
                for phrase in _expand_template_for_embedding(ex, intent.slots):
                    pairs.append((idx, phrase))

        if not pairs:
            self._matrix = np.zeros((0, 1), dtype=np.float32)
            self._row_intents = []
            self._embedded_misses = 0
            self._ready = True
            return 0

        model_id = self.embedder.model_id
        unique_texts = list(dict.fromkeys(p for _, p in pairs))
        hashes = {t: _text_hash(t) for t in unique_texts}
        cached: dict[str, np.ndarray] = {}

        if self.db is not None:
            placeholders = ",".join("?" for _ in unique_texts)
            sql = (
                f"SELECT text_hash, vec FROM intent_embeddings "
                f"WHERE model_id = ? AND text_hash IN ({placeholders})"
            )
            async with self.db.conn.execute(
                sql, (model_id, *(hashes[t] for t in unique_texts))
            ) as cur:
                for row in await cur.fetchall():
                    cached[str(row["text_hash"])] = np.frombuffer(
                        row["vec"], dtype=np.float32
                    ).copy()

        missing_texts = [t for t in unique_texts if hashes[t] not in cached]
        self._embedded_misses = len(missing_texts)

        if missing_texts:
            loop = asyncio.get_running_loop()
            vecs = await loop.run_in_executor(
                embed_pool,
                lambda: self.embedder.embed_texts(missing_texts, is_query=False),
            )
            ts = datetime.now(UTC).isoformat(timespec="seconds")
            to_insert: list[tuple[str, str, bytes, str]] = []
            for t, v in zip(missing_texts, vecs, strict=True):
                h = hashes[t]
                v32 = np.asarray(v, dtype=np.float32)
                cached[h] = v32
                to_insert.append((model_id, h, v32.tobytes(), ts))
            if self.db is not None and to_insert:
                await self.db.conn.executemany(
                    """
                    INSERT OR REPLACE INTO intent_embeddings (model_id, text_hash, vec, updated_at_utc)
                    VALUES (?, ?, ?, ?)
                    """,
                    to_insert,
                )
                await self.db.conn.commit()

        mat = np.vstack([cached[hashes[phrase]] for _, phrase in pairs]).astype(
            np.float32
        )
        self._matrix = mat
        self._row_intents = [idx for idx, _ in pairs]
        self._ready = True
        log.info(
            "semantic router index ready: %d intents, %d examples (%d embedded, %d cached)",
            len(self._eligible),
            len(pairs),
            self._embedded_misses,
            len(unique_texts) - self._embedded_misses,
        )
        return len(pairs)

    async def score(self, utterance: str) -> list[SemanticMatch]:
        """Score eligible guard-passing intents with extractable typed slots."""
        if not self._ready or self._matrix is None or len(self._row_intents) == 0:
            return []
        norm = normalize(utterance)
        if not norm:
            return []

        loop = asyncio.get_running_loop()
        q_mat = await loop.run_in_executor(
            embed_pool, lambda: self.embedder.embed_texts([norm], is_query=True)
        )
        q_vec = q_mat[0]
        sims = self._matrix @ q_vec

        # Max cosine similarity per eligible intent index
        best_by_idx: dict[int, float] = {}
        for row_i, intent_idx in enumerate(self._row_intents):
            sc = float(sims[row_i])
            if intent_idx not in best_by_idx or sc > best_by_idx[intent_idx]:
                best_by_idx[intent_idx] = sc

        matches: list[SemanticMatch] = []
        for intent_idx, sc in best_by_idx.items():
            intent = self._eligible[intent_idx]
            if intent.definition.guard is not None:
                gfn = self.guards.get(intent.definition.guard)
                if gfn is None:
                    continue
                ok_g = gfn()
                if inspect.isawaitable(ok_g):
                    ok_g = await ok_g
                if not ok_g:
                    continue
            args = extract_typed_slots(norm, intent)
            if args is None:
                continue
            matches.append(SemanticMatch(intent=intent, score=sc, args=args))

        matches.sort(key=lambda m: m.score, reverse=True)
        return matches

    async def route(self, turn: Turn) -> RouteDecision:
        """Route `turn` via semantic similarity, emitting `ROUTE_DECISION` on Tier-2 match."""
        if not self._ready:
            return RouteDecision.agent()
        if turn.trace is not None:
            turn.trace.mark("semantic_start")
        try:
            dec = await self._match(turn)
        finally:
            if turn.trace is not None:
                turn.trace.mark("semantic_end")

        if dec.tier == 2:
            if turn.trace is not None:
                turn.trace.meta["route_tier"] = 2
                if dec.intent is not None:
                    turn.trace.meta["intent"] = dec.intent
            self.bus.emit(route_decision(turn.id, 2, dec.intent, dec.confidence))
        return dec

    async def _match(self, turn: Turn) -> RouteDecision:
        ranked = await self.score(turn.utterance)
        if not ranked:
            return RouteDecision.agent()

        top = ranked[0]
        second_score = ranked[1].score if len(ranked) > 1 else -1.0
        margin = top.score - second_score

        if top.score >= self.accept and margin >= self.min_margin:
            return RouteDecision(
                tier=2,
                intent=top.intent.definition.id,
                handler_id=top.intent.definition.handler,
                confidence=round(top.score, 4),
                args=top.args,
            )

        if top.score >= self.ask:
            top_cands = [m for m in ranked[:3] if m.score >= self.ask]
            options = [
                {
                    "n": i,
                    "id": m.intent.definition.id,
                    "value": m.intent.definition.id,
                    "label": _human_intent_label(m.intent),
                    "score": round(m.score, 3),
                }
                for i, m in enumerate(top_cands, 1)
            ]
            by_id = {m.intent.definition.id: m for m in top_cands}
            try:
                picked = await self.prompts.open(
                    "select",
                    turn.id,
                    "Did you mean one of these?",
                    options=options,
                    expires_s=self.select_s,
                )
            except PromptAborted:
                return RouteDecision(
                    tier=2,
                    intent=top.intent.definition.id,
                    handler_id=top.intent.definition.handler,
                    confidence=round(top.score, 4),
                    cancelled=True,
                    cancel_reason="Cancelled.",
                )
            if picked is None:
                return RouteDecision(
                    tier=2,
                    intent=None,
                    handler_id=None,
                    confidence=round(top.score, 4),
                    cancelled=True,
                    cancel_reason="Cancelled.",
                )
            picked_id = (
                picked.get("value", picked.get("id"))
                if isinstance(picked, dict)
                else picked
            )
            chosen = by_id.get(str(picked_id))
            if chosen is None:
                return RouteDecision.agent()
            return RouteDecision(
                tier=2,
                intent=chosen.intent.definition.id,
                handler_id=chosen.intent.definition.handler,
                confidence=round(chosen.score, 4),
                args=chosen.args,
            )

        return RouteDecision.agent()
