"""Pluggable typed slot resolvers and `SlotRegistry` for the Tier-1 router.

Layer:
    Router / Slots. Parses raw slot substrings captured by Tier-1 grammar
    templates into typed values (`number`, `percent`, `duration` in seconds,
    `ordinal`, `enum`, `text`, `expression`, `url`) or delegates to live
    entity/window resolvers registered at daemon start-up.

Boundaries:
    - Resolvers return `Resolved`, `Ambiguous`, or `Unresolved`; they never
      open user prompts directly (`Tier1Router` handles `Ambiguous`).
    - `resolve_url` checks URL shape only; URL safety (blocking localhost,
      IPs, non-http schemes) is enforced by `web.open_url`.

Feature flags:
    - None for built-in resolvers; entity and window resolvers are added by
      their respective subsystems.

Concurrency:
    - `SlotRegistry.resolve()` supports both synchronous and async resolvers
      on the daemon's `asyncio` event loop.

Invariants:
    - `resolve_duration()` returns positive durations in **seconds**.
    - `resolve_expression()` validates syntax via `calc()` so non-math prose
      falls through as `Unresolved`.

Failure modes:
    - Unknown slot types or invalid values return `Unresolved(reason)` rather
      than raising.

Side effects:
    - None for built-in resolvers.

References:
    - Phase 2 Guide v2.0.6 (§3.4).
"""

import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Resolved:
    """Successful slot resolution carrying the typed `value`."""

    value: Any


@dataclass
class Ambiguous:
    """Multiple matching candidates requiring a user `select` prompt."""

    candidates: list[dict[str, Any]]
    prompt_text: str = "Which one?"


@dataclass
class Unresolved:
    """Failed slot resolution with a diagnostic `reason` (causes fall-through)."""

    reason: str


SlotOutcome = Resolved | Ambiguous | Unresolved


@dataclass
class SlotSpec:
    """Runtime slot specification derived from `SlotConfig`."""

    type: str
    values: list[str] = field(default_factory=list)
    optional: bool = False
    source: str | None = None  # YAML alias: `from`


ResolverFn = Callable[[str, SlotSpec], Awaitable[SlotOutcome] | SlotOutcome]

_NUM_RE = re.compile(r"^-?\d+(?:\.\d+)?$")
_PERCENT_RE = re.compile(r"^(\d+(?:\.\d+)?)\s*(?:%|percent)?$")
_ORDINAL_WORDS: dict[str, int] = {
    "one": 1,
    "first": 1,
    "two": 2,
    "second": 2,
    "three": 3,
    "third": 3,
    "four": 4,
    "fourth": 4,
    "five": 5,
    "fifth": 5,
    "six": 6,
    "sixth": 6,
    "seven": 7,
    "seventh": 7,
    "eight": 8,
    "eighth": 8,
    "nine": 9,
    "ninth": 9,
    "ten": 10,
    "tenth": 10,
}
_DURATION_PART_RE = re.compile(
    r"(?:(\d+(?:\.\d+)?|a|an)\s*(hours?|hrs?|h|minutes?|mins?|m|seconds?|secs?|s))"
)
_HALF_RE = re.compile(r"\band a half\b")
_UNIT_SECONDS = {
    "h": 3600,
    "hr": 3600,
    "hrs": 3600,
    "hour": 3600,
    "hours": 3600,
    "m": 60,
    "min": 60,
    "mins": 60,
    "minute": 60,
    "minutes": 60,
    "s": 1,
    "sec": 1,
    "secs": 1,
    "second": 1,
    "seconds": 1,
}


def resolve_number(raw: str, _spec: SlotSpec) -> SlotOutcome:
    """Parse an integer or decimal number string."""
    s = raw.strip()
    if not _NUM_RE.match(s):
        return Unresolved(f"not a number: {raw!r}")
    return Resolved(float(s) if "." in s else int(s))


def resolve_percent(raw: str, _spec: SlotSpec) -> SlotOutcome:
    """Parse a percentage value (with optional `%` or `"percent"` suffix)."""
    s = raw.strip().lower()
    m = _PERCENT_RE.match(s)
    if not m:
        return Unresolved(f"not a percent: {raw!r}")
    num_s = m.group(1)
    val: int | float = float(num_s) if "." in num_s else int(num_s)
    return Resolved(val)


def resolve_duration(raw: str, _spec: SlotSpec) -> SlotOutcome:
    """Parse a spoken duration (e.g. `"5 minutes and a half"`) into seconds."""
    s = raw.strip().lower()
    if not s:
        return Unresolved("empty duration")
    has_half = bool(_HALF_RE.search(s))
    cleaned = _HALF_RE.sub("", s)
    parts = list(_DURATION_PART_RE.finditer(cleaned))
    if not parts:
        return Unresolved(f"not a duration: {raw!r}")
    # Ensure no unrelated leftover words remain outside matched parts and 'and'
    remainder = _DURATION_PART_RE.sub("", cleaned)
    remainder = re.sub(r"\band\b", "", remainder).strip()
    if remainder:
        return Unresolved(f"unrecognized duration text: {remainder!r}")
    total_s = 0.0
    last_unit_s = 0
    for m in parts:
        qty_raw, unit = m.group(1), m.group(2)
        qty = 1.0 if qty_raw in ("a", "an") else float(qty_raw)
        unit_s = _UNIT_SECONDS[unit]
        total_s += qty * unit_s
        last_unit_s = unit_s
    if has_half:
        total_s += 0.5 * last_unit_s
    if total_s <= 0:
        return Unresolved("duration must be positive")
    return Resolved(int(total_s) if total_s.is_integer() else total_s)


def resolve_ordinal(raw: str, _spec: SlotSpec) -> SlotOutcome:
    """Parse a 1-based ordinal (`"second"`, `"#2"`) or `"last"`."""
    s = raw.strip().lower()
    if s in ("last", "the last", "the last one", "last one"):
        return Resolved("last")
    s = re.sub(r"^(?:the\s+|number\s+|option\s+|#)", "", s)
    s = re.sub(r"\s+one$", "", s).strip()
    if s.isdigit() and int(s) >= 1:
        return Resolved(int(s))
    if s in _ORDINAL_WORDS:
        return Resolved(_ORDINAL_WORDS[s])
    return Unresolved(f"not an ordinal: {raw!r}")


def resolve_enum(raw: str, spec: SlotSpec) -> SlotOutcome:
    """Match `raw` case-insensitively against `spec.values`."""
    s = raw.strip().lower()
    allowed = {v.lower(): v for v in spec.values}
    if s in allowed:
        return Resolved(allowed[s])
    return Unresolved(f"{raw!r} not in {spec.values}")


def resolve_text(raw: str, _spec: SlotSpec) -> SlotOutcome:
    """Accept any non-empty trimmed text string."""
    s = raw.strip()
    if not s:
        return Unresolved("empty text")
    return Resolved(s)


def resolve_expression(raw: str, _spec: SlotSpec) -> SlotOutcome:
    """Resolve a spoken/typed arithmetic expression; reject non-math prose so it falls through."""
    from ..handlers.system.calc import calc, spoken_to_expr

    s = raw.strip()
    if not s or not re.search(r"\d", s):
        return Unresolved("no digits in expression")
    try:
        expr = spoken_to_expr(s)
        # Require at least one operator or allowed function so bare numbers don't hijack chat.
        if not any(ch in expr for ch in "+-*/%") and "(" not in expr:
            return Unresolved("not an arithmetic expression")
        calc(expr)
    except (SyntaxError, ValueError, ZeroDivisionError) as exc:
        return Unresolved(f"invalid math expression: {exc}")
    return Resolved(expr)


_SPOKEN_DOT_RE = re.compile(r"\s+dot\s+", re.IGNORECASE)
_URL_SHAPE_RE = re.compile(
    r"^(?:[a-zA-Z][a-zA-Z0-9+.-]*://\S+|localhost(?::\d+)?(?:/\S*)?|"
    r"[a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)+(?::\d+)?(?:/\S*)?|"
    r"javascript:\S+|data:\S+|file:\S+)$",
    re.IGNORECASE,
)


def resolve_url(raw: str, _spec: SlotSpec) -> SlotOutcome:
    """Recognize URL/host-shaped text (including spoken 'github dot com'); safety is enforced in web.open_url."""
    cleaned = _SPOKEN_DOT_RE.sub(".", raw.strip())
    if " " in cleaned or not _URL_SHAPE_RE.match(cleaned):
        return Unresolved(f"not a url: {raw!r}")
    return Resolved(cleaned)


class SlotRegistry:
    """Registry mapping slot type names to resolver callables."""

    def __init__(self) -> None:
        """Initialise an empty slot resolver registry."""
        self._resolvers: dict[str, ResolverFn] = {}

    def register(self, slot_type: str, fn: ResolverFn) -> None:
        """Register resolver `fn` for `slot_type`."""
        self._resolvers[slot_type] = fn

    def has(self, slot_type: str) -> bool:
        """Return `True` if a resolver is registered for `slot_type`."""
        return slot_type in self._resolvers

    async def resolve(self, raw: str, spec: SlotSpec) -> SlotOutcome:
        """Resolve `raw` using the resolver registered for `spec.type`."""
        fn = self._resolvers.get(spec.type)
        if fn is None:
            return Unresolved(f"unknown slot type {spec.type!r}")
        res = fn(raw, spec)
        if isinstance(res, (Resolved, Ambiguous, Unresolved)):
            return res
        return await res


def default_slot_registry() -> SlotRegistry:
    """Build a `SlotRegistry` pre-populated with the 8 built-in typed resolvers."""
    reg = SlotRegistry()
    reg.register("number", resolve_number)
    reg.register("percent", resolve_percent)
    reg.register("duration", resolve_duration)
    reg.register("ordinal", resolve_ordinal)
    reg.register("enum", resolve_enum)
    reg.register("text", resolve_text)
    reg.register("expression", resolve_expression)
    reg.register("url", resolve_url)
    return reg
