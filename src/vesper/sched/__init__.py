"""Local scheduler package: preferences, deterministic time parsing, job store, and runner.

Layer:
    Data / Scheduler. Owns `Prefs` (`preferences` table), `timeparse`
    (`parse_when`, `parse_clock_reply`, `format_readback`), `JobStore` (`jobs`
    table with atomic `CLAIM_SQL` and restart reconciliation), and `JobRunner`
    (async delivery loop with `notify-send` and unacknowledged repeats).

Boundaries:
    - Local SQLite scheduler only (cloud scheduler is Phase 3+ and not
      implemented).

Feature flags:
    - Gated by `features.scheduler`.

Concurrency:
    - Async SQLite and `JobRunner.loop()` on the daemon's `asyncio` event
      loop; `warm_dateparser_in_background()` runs on a daemon worker thread.

Invariants:
    - Atomic `CLAIM_SQL` ensures a due job is claimed at most once.

Failure modes:
    - Overdue jobs within `scheduler.grace_s` fire late; older ones are marked
      `missed`.

Side effects:
    - Reads/writes `preferences` and `jobs` in `vesper.db`, emits
      `REMINDER_FIRED` events, and invokes `notify-send`.

References:
    - Design v2.0.6 (Scheduler), Phase 2 Guide v2.0.6 (§8).
"""

from .prefs import VALID_PREF_SOURCES, Pref, Prefs
from .runner import JobRunner
from .store import Job, JobStore, make_idempotency_key
from .timeparse import (
    NeedsPreference,
    Parsed,
    Unparseable,
    format_readback,
    parse_clock_reply,
    parse_when,
    warm_dateparser_in_background,
    warm_dateparser_sync,
)

__all__ = [
    "VALID_PREF_SOURCES",
    "Job",
    "JobRunner",
    "JobStore",
    "NeedsPreference",
    "Parsed",
    "Pref",
    "Prefs",
    "Unparseable",
    "format_readback",
    "make_idempotency_key",
    "parse_clock_reply",
    "parse_when",
    "warm_dateparser_in_background",
    "warm_dateparser_sync",
]
