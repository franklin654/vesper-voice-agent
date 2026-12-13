"""Entity name normalisation, `rapidfuzz` scoring, and ambiguity pick rules.

Layer:
    Data / Index (Ranking). Shared scoring logic for apps, files, music,
    bookmarks, and recents, including kind-word extension hints (e.g.
    `"spreadsheet"` -> `.xlsx`, `.ods`, `.csv`) and strict write-safety
    matching.

Boundaries:
    - Pure CPU string scoring; no I/O or database access.

Feature flags:
    - Threshold defaults mirror `files.pick_hi` (`90.0`), `files.pick_margin`
      (`10.0`), and `files.pick_floor` (`60.0`).

Concurrency:
    - Pure synchronous helpers called from async index searches.

Invariants:
    - `pick(..., for_write=True)` requires a unique exact normalised match
      (`score == 100.0`, runner-up `< 100.0`); any fuzzy match becomes
      `Ambiguous` so writes never silently target the wrong file.

Failure modes:
    - Empty queries return `[]` / `Missing()`.

Side effects:
    - None.

References:
    - Phase 2 Guide v2.0.6 (§4.2).
"""

import re
from collections.abc import Iterable
from pathlib import Path

from rapidfuzz import fuzz

from ..router.normalize import normalize
from .base import Ambiguous, Entity, Missing, PickOutcome, Scored, Single

KIND_WORD_EXTS: dict[str, frozenset[str]] = {
    "spreadsheet": frozenset({".xlsx", ".xls", ".ods", ".csv", ".tsv"}),
    "sheet": frozenset({".xlsx", ".xls", ".ods", ".csv"}),
    "document": frozenset({".docx", ".doc", ".odt", ".pdf", ".rtf", ".txt", ".md"}),
    "doc": frozenset({".docx", ".doc", ".odt", ".pdf", ".txt", ".md"}),
    "pdf": frozenset({".pdf"}),
    "presentation": frozenset({".pptx", ".ppt", ".odp"}),
    "slides": frozenset({".pptx", ".ppt", ".odp"}),
    "image": frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif", ".svg"}),
    "photo": frozenset({".png", ".jpg", ".jpeg", ".webp", ".heic"}),
    "picture": frozenset({".png", ".jpg", ".jpeg", ".webp"}),
    "video": frozenset({".mp4", ".mkv", ".webm", ".avi", ".mov"}),
    "movie": frozenset({".mp4", ".mkv", ".webm", ".avi", ".mov"}),
    "song": frozenset({".mp3", ".flac", ".ogg", ".opus", ".wav", ".m4a"}),
    "music": frozenset({".mp3", ".flac", ".ogg", ".opus", ".wav", ".m4a"}),
    "track": frozenset({".mp3", ".flac", ".ogg", ".opus", ".wav", ".m4a"}),
}

_STOP_WORDS = frozenset(
    {"the", "a", "an", "my", "file", "folder", "app", "application"}
)


def normalize_name(name: str, *, drop_ext: bool = True) -> str:
    """Normalize an entity or query name: drop extension, separators -> spaces, number words -> digits."""
    text = name.strip()
    if drop_ext:
        p = Path(text)
        if p.suffix and len(p.suffix) <= 8 and " " not in p.suffix:
            text = p.stem
    text = re.sub(r"[_\-.]+", " ", text)
    return normalize(text)


def extract_query_and_exts(query: str) -> tuple[str, set[str]]:
    """Strip kind words like 'spreadsheet' from a query and return implied file extensions."""
    norm = normalize_name(query, drop_ext=False)
    tokens = norm.split()
    exts: set[str] = set()
    kept: list[str] = []
    for tok in tokens:
        if tok in KIND_WORD_EXTS:
            exts.update(KIND_WORD_EXTS[tok])
            continue
        if tok in _STOP_WORDS:
            continue
        kept.append(tok)
    cleaned = " ".join(kept) or norm
    return cleaned, exts


def score_entity(
    query: str,
    entity: Entity,
    *,
    recent_ids: set[str] | None = None,
    implied_exts: set[str] | None = None,
) -> float:
    """Compute a 0..100 match score for `entity` against `query`."""
    q_norm = normalize_name(query, drop_ext=False)
    if not q_norm:
        return 0.0

    drop_ext = entity.kind in ("file", "track")
    candidates = [normalize_name(entity.name, drop_ext=drop_ext)]
    for alias in entity.aliases:
        a = normalize_name(alias, drop_ext=False)
        if a:
            candidates.append(a)

    best = 0.0
    exact = False
    q_compact = q_norm.replace(" ", "")
    q_tokens = q_norm.split()
    for cand in candidates:
        if not cand:
            continue
        if cand == q_norm:
            exact = True
            best = 100.0
            break
        if len(q_tokens) >= 2 and q_compact == cand.replace(" ", ""):
            best = max(best, 98.0)
            continue
        wr = fuzz.WRatio(q_norm, cand)
        tsr = fuzz.token_set_ratio(q_norm, cand)
        # Blend WRatio and token_set_ratio so partial-token matches rank well without
        # falsely hitting 100 on non-exact strings.
        blended = min(98.0, 0.65 * wr + 0.35 * tsr)
        # Guard against a single incidental word in a long phrase matching a short alias
        # (e.g. "bottom got media file" vs alias "media").
        c_tokens = cand.split()
        if len(q_tokens) >= 2 and c_tokens:
            covered = sum(
                1
                for qt in q_tokens
                if any(
                    qt == ct or (len(qt) >= 3 and qt in ct) or fuzz.ratio(qt, ct) >= 80
                    for ct in c_tokens
                )
            )
            cov = covered / len(q_tokens)
            if cov < 0.5:
                blended = min(blended, 55.0 + 40.0 * cov)
        best = max(best, blended)

    if not exact and best > 0.0:
        bonus = 0.0
        if recent_ids and entity.id in recent_ids:
            bonus += 3.0
        if implied_exts and entity.path:
            ext = Path(entity.path).suffix.lower()
            if ext in implied_exts:
                bonus += 6.0
        best = min(99.0, best + bonus)

    return round(best, 2)


def rank_entities(
    query: str,
    entities: Iterable[Entity],
    *,
    limit: int = 10,
    floor: float = 40.0,
    recent_ids: set[str] | None = None,
    use_kind_words: bool = True,
) -> list[Scored]:
    """Score and sort `entities` against `query`, returning up to `limit` hits >= `floor`."""
    q_clean, implied_exts = (
        extract_query_and_exts(query)
        if use_kind_words
        else (normalize_name(query, drop_ext=False), set())
    )
    if not q_clean:
        return []
    scored: list[Scored] = []
    for ent in entities:
        s = score_entity(
            q_clean,
            ent,
            recent_ids=recent_ids,
            implied_exts=implied_exts if implied_exts else None,
        )
        if s >= floor:
            scored.append(Scored(entity=ent, score=s))
    scored.sort(
        key=lambda item: (
            item.score,
            1 if (recent_ids and item.entity.id in recent_ids) else 0,
            -len(item.entity.name),
        ),
        reverse=True,
    )
    return scored[:limit]


def pick(
    scored: list[Scored],
    hi: float = 90.0,
    margin: float = 10.0,
    floor: float = 60.0,
    *,
    for_write: bool = False,
) -> PickOutcome:
    """Decide whether ranked results resolve unambiguously to one entity.

    Reads/opens proceed on `Single` when score >= hi with clear margin.
    Writes (`for_write=True`) require an exact unique normalized match (score == 100,
    no second 100); any fuzzy match becomes `Ambiguous` so the user confirms first.
    """
    if not scored or scored[0].score < floor:
        return Missing()
    if for_write:
        if scored[0].score >= 100.0 and (len(scored) == 1 or scored[1].score < 100.0):
            return Single(scored[0])
        return Ambiguous(scored[:5])
    if scored[0].score >= hi and (
        len(scored) == 1 or scored[0].score - scored[1].score >= margin
    ):
        return Single(scored[0])
    return Ambiguous(scored[:5])
