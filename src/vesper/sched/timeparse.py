"""Deterministic natural-language time parsing with `time_word.*` preference lookup.

Layer:
    Data / Scheduler. Parses ISO 8601 strings, relative durations (`"in 10
    minutes"`), clock times paired with time words (`"8 in the morning"`),
    bare time words via `Prefs` (`"tomorrow morning"`), bare hours (`"at 5"`),
    and general natural dates via `dateparser`.

Boundaries:
    - Pure parsing logic; never invents default times for unconfigured time
      words (returns `NeedsPreference` instead so the handler can ask).

Feature flags:
    - Used by `features.scheduler`.

Concurrency:
    - Synchronous parsing; `warm_dateparser_in_background()` pre-imports and
      warms `dateparser` on a daemon thread at start-up to avoid first-turn
      latency.

Invariants:
    - Rejects any target time less than `MIN_LEAD_S = 30.0` seconds in the
      future as `Unparseable("that time has passed")`.

Failure modes:
    - Returns `NeedsPreference` or `Unparseable` rather than raising on user
      input errors.

Side effects:
    - `warm_dateparser_in_background()` spawns a short-lived daemon thread.

References:
    - Phase 2 Guide v2.0.6 (§8.2).
"""

import logging
import re
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from ..router.normalize import normalize

log = logging.getLogger(__name__)

TIME_WORDS = ("morning", "afternoon", "evening", "night")
TIME_WORD_PERIOD: dict[str, str] = {
    "morning": "am",
    "afternoon": "pm",
    "evening": "pm",
    "night": "pm",
}

MIN_LEAD_S = 30.0

_DURATION_PREFIX_RE = re.compile(r"^(?:in|after)\s+(.+)$", re.IGNORECASE)
_DURATION_PART_RE = re.compile(
    r"(?:(\d+(?:\.\d+)?|a|an)\s*(days?|d|hours?|hrs?|h|minutes?|mins?|m|seconds?|secs?|s))\b"
)
_HALF_RE = re.compile(r"\band a half\b")
_UNIT_SECONDS = {
    "d": 86400,
    "day": 86400,
    "days": 86400,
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

# Matches "8 in the morning", "at 6:30 in the evening", "9 at night"
_CLOCK_WITH_WORD_RE = re.compile(
    r"\b(\d{1,2})(?::(\d{2}))?\s*(?:o'?clock\s*)?(?:in\s+the|at)\s+(morning|afternoon|evening|night)\b",
    re.IGNORECASE,
)
_EXPLICIT_CLOCK_RE = re.compile(
    r"(?:\b\d{1,2}:\d{2}\b|\b\d{1,2}\s*(?:a\.?m\.?|p\.?m\.?)\b|\bat\s+\d{1,2}\b)",
    re.IGNORECASE,
)
_TIME_WORD_RE = re.compile(
    r"(?:\b(?:in\s+the|at)\s+)?\b(morning|afternoon|evening|night)\b", re.IGNORECASE
)
_BARE_AT_HOUR_RE = re.compile(r"^at\s+(\d{1,2})(?::(\d{2}))?$")
_CLOCK_REPLY_RE = re.compile(
    r"^(?:at\s+)?(\d{1,2})(?:(?::|\s+)(\d{2}))?\s*(a\.?m\.?|p\.?m\.?)?$",
    re.IGNORECASE,
)
_HALF_PAST_RE = re.compile(r"^half\s+past\s+(\d{1,2})\s*(a\.?m\.?|p\.?m\.?)?$")
_QUARTER_PAST_RE = re.compile(r"^quarter\s+past\s+(\d{1,2})\s*(a\.?m\.?|p\.?m\.?)?$")

_dateparser_warm_ms: float | None = None


@dataclass(frozen=True)
class Parsed:
    """Successfully parsed timezone-aware `due_at` datetime."""

    due_at: datetime
    raw: str


@dataclass(frozen=True)
class NeedsPreference:
    """Bare time word (e.g. `"morning"`) that has no saved `time_word.<word>` preference."""

    word: str


@dataclass(frozen=True)
class Unparseable:
    """Failed time parse with a user-facing `reason`."""

    reason: str


WhenOutcome = Parsed | NeedsPreference | Unparseable


def warm_dateparser_sync() -> float:
    """Import `dateparser` and warm its parser caches; return elapsed ms."""
    global _dateparser_warm_ms
    t0 = time.perf_counter()
    import dateparser

    dateparser.parse("tomorrow at 8 am")
    elapsed = (time.perf_counter() - t0) * 1000.0
    _dateparser_warm_ms = elapsed
    log.info("dateparser warmed in %.1f ms", elapsed)
    return elapsed


def warm_dateparser_in_background() -> threading.Thread:
    """Warm `dateparser` on a daemon worker thread at startup."""
    th = threading.Thread(
        target=warm_dateparser_sync, name="vesper-dateparser-warm", daemon=True
    )
    th.start()
    return th


def _parse_relative_duration(norm: str) -> timedelta | None:
    m = _DURATION_PREFIX_RE.match(norm)
    if not m:
        return None
    body = m.group(1).strip()
    has_half = bool(_HALF_RE.search(body))
    cleaned = _HALF_RE.sub("", body)
    parts = list(_DURATION_PART_RE.finditer(cleaned))
    if not parts:
        return None
    remainder = _DURATION_PART_RE.sub("", cleaned)
    remainder = re.sub(r"\band\b", "", remainder).strip()
    if remainder:
        return None
    total_s = 0.0
    last_unit_s = 0
    for part in parts:
        qty_raw, unit = part.group(1), part.group(2)
        qty = 1.0 if qty_raw in ("a", "an") else float(qty_raw)
        unit_s = _UNIT_SECONDS[unit]
        total_s += qty * unit_s
        last_unit_s = unit_s
    if has_half:
        total_s += 0.5 * last_unit_s
    if total_s <= 0:
        return None
    return timedelta(seconds=total_s)


def _apply_period(hour: int, minute: int, period: str | None) -> tuple[int, int] | None:
    if minute < 0 or minute > 59:
        return None
    if period is not None:
        p = period.replace(".", "").lower()
        if hour < 1 or hour > 12:
            return None
        if p == "am":
            hour = 0 if hour == 12 else hour
        else:
            hour = 12 if hour == 12 else hour + 12
    elif hour < 0 or hour > 23:
        return None
    return hour, minute


def parse_clock_reply(text: str, time_word: str = "morning") -> str | None:
    """Parse a spoken/typed clock reply (e.g. '8', '8:30', 'eight thirty', '7 am') -> 'HH:MM'."""
    norm = normalize(text)
    if not norm:
        return None
    norm = re.sub(r"\bo'?clock\b", "", norm).strip()
    default_period = TIME_WORD_PERIOD.get(time_word.lower(), "am")

    m_half = _HALF_PAST_RE.match(norm)
    if m_half:
        hr = int(m_half.group(1))
        per = m_half.group(2) or (default_period if hr <= 12 else None)
        res = _apply_period(hr, 30, per)
        return f"{res[0]:02d}:{res[1]:02d}" if res else None

    m_q = _QUARTER_PAST_RE.match(norm)
    if m_q:
        hr = int(m_q.group(1))
        per = m_q.group(2) or (default_period if hr <= 12 else None)
        res = _apply_period(hr, 15, per)
        return f"{res[0]:02d}:{res[1]:02d}" if res else None

    m = _CLOCK_REPLY_RE.match(norm)
    if not m:
        return None
    hr = int(m.group(1))
    mn = int(m.group(2)) if m.group(2) is not None else 0
    explicit_per = m.group(3)
    if explicit_per:
        per: str | None = explicit_per
    elif hr <= 12:
        per = default_period
    else:
        per = None
    res = _apply_period(hr, mn, per)
    return f"{res[0]:02d}:{res[1]:02d}" if res else None


def _resolve_tz(tz: str | ZoneInfo | None, now: datetime) -> tuple[ZoneInfo, str]:
    if isinstance(tz, ZoneInfo):
        return tz, tz.key
    if isinstance(tz, str) and tz.strip():
        z = ZoneInfo(tz.strip())
        return z, z.key
    if isinstance(now.tzinfo, ZoneInfo):
        return now.tzinfo, now.tzinfo.key
    z = ZoneInfo("Asia/Kolkata")
    return z, z.key


def parse_when(
    text: str,
    now: datetime,
    tz: str | ZoneInfo | None,
    prefs: Mapping[str, str],
) -> WhenOutcome:
    """Deterministically parse a natural-language time expression or ISO string."""
    raw = text.strip()
    if not raw:
        return Unparseable("no time given")

    tz_obj, tz_name = _resolve_tz(tz, now)
    now_local = (
        now.astimezone(tz_obj) if now.tzinfo is not None else now.replace(tzinfo=tz_obj)
    )

    # 0. Accept explicit ISO 8601 strings (Phase 1 compatibility; naive treated as local tz)
    if re.match(r"^\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}", raw):
        try:
            iso_dt = datetime.fromisoformat(raw)
        except ValueError:
            pass
        else:
            if iso_dt.tzinfo is None:
                iso_dt = iso_dt.replace(tzinfo=tz_obj)
            else:
                iso_dt = iso_dt.astimezone(tz_obj)
            if (iso_dt - now_local).total_seconds() < MIN_LEAD_S:
                return Unparseable("that time has passed")
            return Parsed(due_at=iso_dt, raw=raw)

    # 1. Normalize number words -> digits while preserving ':'
    norm = normalize(raw)
    if not norm:
        return Unparseable("no time given")

    # 2. Explicit relative durations ("in 10 minutes", "in an hour", "in 2 hours 30 minutes")
    delta = _parse_relative_duration(norm)
    if delta is not None:
        due = now_local + delta
        if (due - now_local).total_seconds() < MIN_LEAD_S:
            return Unparseable("that time has passed")
        return Parsed(due_at=due, raw=raw)

    # 3. Time word paired with an explicit clock time ("8 in the morning", "at 6 in the evening")
    def _replace_clock_word(match: re.Match[str]) -> str:
        hr, mn, word = match.group(1), match.group(2), match.group(3).lower()
        period = TIME_WORD_PERIOD[word]
        return f"{hr}:{mn} {period}" if mn else f"{hr} {period}"

    work = _CLOCK_WITH_WORD_RE.sub(_replace_clock_word, norm)

    # 4. Bare time word without a clock time ("tomorrow morning", "this evening")
    if not _EXPLICIT_CLOCK_RE.search(work):
        m_tw = _TIME_WORD_RE.search(work)
        if m_tw is not None:
            word = m_tw.group(1).lower()
            pref_val = prefs.get(f"time_word.{word}")
            if not pref_val:
                return NeedsPreference(word=word)
            work = _TIME_WORD_RE.sub(f"at {pref_val}", work, count=1).strip()

    # 5. Bare hour with no am/pm ("at 5", "at 8:30") -> nearest future occurrence
    m_bare = _BARE_AT_HOUR_RE.match(work)
    if m_bare is not None:
        hr = int(m_bare.group(1))
        mn = int(m_bare.group(2)) if m_bare.group(2) is not None else 0
        if hr > 23 or mn > 59:
            return Unparseable(f"invalid clock time: {raw!r}")
        candidates: list[datetime] = []
        if 1 <= hr <= 12:
            for h24 in (hr % 12, (hr % 12) + 12):
                for day_off in (0, 1):
                    cand = (now_local + timedelta(days=day_off)).replace(
                        hour=h24, minute=mn, second=0, microsecond=0
                    )
                    if (cand - now_local).total_seconds() >= MIN_LEAD_S:
                        candidates.append(cand)
        else:
            for day_off in (0, 1):
                cand = (now_local + timedelta(days=day_off)).replace(
                    hour=hr, minute=mn, second=0, microsecond=0
                )
                if (cand - now_local).total_seconds() >= MIN_LEAD_S:
                    candidates.append(cand)
        if not candidates:
            return Unparseable("that time has passed")
        return Parsed(due_at=min(candidates), raw=raw)

    # 6. Delegate remaining natural-language dates/times to dateparser
    import dateparser

    # Normalize "5 pm friday" -> dateparser handles both orders; pass naive local base + TIMEZONE
    dp_settings = {
        "TIMEZONE": tz_name,
        "TO_TIMEZONE": tz_name,
        "RETURN_AS_TIMEZONE_AWARE": True,
        "PREFER_DATES_FROM": "future",
        "RELATIVE_BASE": now_local.replace(tzinfo=None),
    }
    dt = dateparser.parse(work, settings=dp_settings)
    if dt is None:
        # Try stripping leading "at " or "on " if dateparser stumbled on preposition
        stripped = re.sub(r"^(?:at|on|for)\s+", "", work).strip()
        if stripped != work:
            dt = dateparser.parse(stripped, settings=dp_settings)
    if dt is None:
        return Unparseable(f"could not understand time {raw!r}")

    dt_local = dt.astimezone(tz_obj)
    # If dateparser picked a clock time earlier today for e.g. "at 8 am", bump to tomorrow
    if (
        (dt_local - now_local).total_seconds() < MIN_LEAD_S
        and dt_local.date() == now_local.date()
        and not any(
            kw in work
            for kw in (
                "today",
                "yesterday",
                "tomorrow",
                "monday",
                "tuesday",
                "wednesday",
                "thursday",
                "friday",
                "saturday",
                "sunday",
            )
        )
    ):
        dt_local = dt_local + timedelta(days=1)

    if (dt_local - now_local).total_seconds() < MIN_LEAD_S:
        return Unparseable("that time has passed")
    return Parsed(due_at=dt_local, raw=raw)


def format_readback(due_at: datetime) -> str:
    """Format a timezone-aware datetime for human-friendly read-back."""
    hour12 = due_at.hour % 12 or 12
    ampm = "AM" if due_at.hour < 12 else "PM"
    return (
        f"{due_at.strftime('%A')} {due_at.day} {due_at.strftime('%B')}, "
        f"{hour12}:{due_at.minute:02d} {ampm}"
    )
