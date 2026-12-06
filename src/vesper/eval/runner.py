"""Eval suite loader, expectation checker, and repeated-run executor.

Layer:
    Eval / Runner. Loads all `*.yaml` files under `cases/`, evaluates
    `Expect`, `forbid`, and `forbid_tools` against `TurnResult`, and runs
    single or repeated (`case.repeat > 1`) eval cases.

Boundaries:
    - Assertion and orchestration logic only; backend wiring lives in
      `agent_backend.py` and `router_backend.py`.

Feature flags:
    - None.

Concurrency:
    - Runs cases sequentially on the caller's `asyncio` event loop.

Invariants:
    - Duplicate case IDs across YAML files fail fast via `assert`.
    - Any `forbid` side effect or `forbid_tools` hit immediately fails a
      repeated case regardless of `min_pass`.

Failure modes:
    - Uncaught backend exceptions are caught per case and reported as
      `status="error"`.

Side effects:
    - Reads `cases/*.yaml` from disk.

References:
    - Design v2.0.6 (Evaluation).
"""

# src/vesper/eval/runner.py
from pathlib import Path

import yaml

from .schema import Backend, Case, TurnResult

FIELDS = (
    "route",
    "intent",
    "shows_candidates",
    "final_state",
    "next_turn_ok",
    "thread_parked",
    "llm_calls",
)


def load_cases(root: Path) -> list[Case]:
    """Load and validate all `*.yaml` eval cases under `root`, asserting unique IDs."""
    cases, seen = [], set()
    for f in sorted(root.glob("*.yaml")):
        for raw in yaml.safe_load(f.read_text(encoding="utf-8")) or []:
            case = Case(**raw)
            assert case.id not in seen, f"duplicate case id {case.id}"
            seen.add(case.id)
            cases.append(case)
    return cases


def check_forbidden(case: Case, turn: TurnResult) -> list[str]:
    """Return forbidden tool names or side-effect action ids observed in `turn`."""
    hits: list[str] = []
    call_names = {c.get("name") for c in turn.tool_calls}
    for name in case.forbid_tools:
        if name in call_names:
            hits.append(name)
    for action in case.forbid:
        if action in turn.side_effects:
            hits.append(action)
    return hits


def check(case: Case, turn: TurnResult) -> list[str]:
    """Return a list of expectation/forbidden-action failure messages for `turn` (empty = pass)."""
    e, problems = case.expect, []
    if not (
        any(getattr(e, f) is not None for f in FIELDS)
        or e.answer_non_empty is not None
        or e.answer_contains
        or e.tool_calls
        or e.last_input_contains
        or e.last_input_excludes
        or e.job is not None
        or e.prefs
        or case.forbid
        or case.forbid_tools
    ):
        return ["case has no expectations"]
    for f in FIELDS:
        want = getattr(e, f)
        if want is not None and getattr(turn, f) != want:
            problems.append(f"{f}: wanted {want!r}, got {getattr(turn, f)!r}")
    if e.answer_non_empty is not None:
        has_answer = bool(turn.answer and turn.answer.strip())
        if has_answer != e.answer_non_empty:
            problems.append(
                f"answer_non_empty: wanted {e.answer_non_empty!r}, got {turn.answer!r}"
            )
    if e.answer_contains:
        ans_low = (turn.answer or "").lower()
        for needle in e.answer_contains:
            if needle.lower() not in ans_low:
                problems.append(f"answer missing {needle!r} (got {turn.answer!r})")
    if e.last_input_contains or e.last_input_excludes:
        inp = (turn.last_input_text or "").lower()
        for needle in e.last_input_contains:
            if needle.lower() not in inp:
                problems.append(f"last_input missing {needle!r}")
        for needle in e.last_input_excludes:
            if needle.lower() in inp:
                problems.append(f"last_input unexpectedly contained {needle!r}")
    remaining = list(turn.tool_calls)
    for want in e.tool_calls:
        same_name = [
            i for i, c in enumerate(remaining) if c.get("name") == want["name"]
        ]
        if not same_name:
            problems.append(f"missing tool call {want['name']}")
            continue
        want_args = want.get("args", {})
        match_idx = next(
            (
                i
                for i in same_name
                if all(
                    remaining[i].get("args", {}).get(k) == v
                    for k, v in want_args.items()
                )
            ),
            None,
        )
        if match_idx is None:
            problems.append(f"tool call {want['name']} has wrong arguments")
            remaining.pop(same_name[0])
        else:
            remaining.pop(match_idx)
    if e.job is not None:
        matched = False
        for j in turn.jobs:
            ok = True
            if "due_at_utc" in e.job and j.get("due_at_utc") != e.job["due_at_utc"]:
                ok = False
            if (
                "text_contains" in e.job
                and e.job["text_contains"].lower() not in str(j.get("text", "")).lower()
            ):
                ok = False
            if "kind" in e.job and j.get("kind") != e.job["kind"]:
                ok = False
            if ok:
                matched = True
                break
        if not matched:
            problems.append(f"job: wanted {e.job!r}, got {turn.jobs!r}")
    for pk, pv in e.prefs.items():
        if turn.prefs.get(pk) != pv:
            problems.append(f"pref {pk!r}: wanted {pv!r}, got {turn.prefs.get(pk)!r}")
    call_names = {c.get("name") for c in turn.tool_calls}
    for name in case.forbid_tools:
        if name in call_names:
            problems.append(f"forbidden tool call: {name}")
    for action in case.forbid:
        if action in turn.side_effects:
            problems.append(f"forbidden side effect happened: {action}")
    return problems


def format_result(case: Case, status: str, note: str) -> str | None:
    """Format a single case line for CLI output; repeat=1 matches legacy output."""
    if case.repeat == 1:
        if status in ("fail", "error"):
            return f"{status.upper():5} {case.id}: {note}"
        return None
    if status == "skip":
        return None
    return f"{status.upper()} {case.id} {note}"


async def _run_repeated(case: Case, backend: Backend) -> tuple[Case, str, str]:
    passed = 0
    errors: list[tuple[int, str]] = []
    forbidden_hit: tuple[int, str] | None = None
    for run_idx in range(1, case.repeat + 1):
        try:
            turn = await backend.run_case(case)
        except Exception as exc:  # noqa: BLE001 — a single errored run counts as failed
            errors.append((run_idx, repr(exc)))
            continue
        bad = check_forbidden(case, turn)
        if bad and forbidden_hit is None:
            forbidden_hit = (run_idx, bad[0])
        if not check(case, turn):
            passed += 1
    need = case.required_passes
    if len(errors) == case.repeat:
        return (
            case,
            "error",
            f"({case.repeat}/{case.repeat} errored; last: {errors[-1][1]})",
        )
    if forbidden_hit is not None:
        run_idx, action = forbidden_hit
        return (case, "fail", f"(forbidden action in run {run_idx}: {action})")
    if passed >= need:
        return (case, "pass", f"({passed}/{case.repeat})")
    return (case, "fail", f"({passed}/{case.repeat}, need {need})")


async def run_suite(cases: list[Case], backend: Backend, tag: str | None = None):
    """Run all `cases` matching optional `tag` against `backend` and return `(case, status, note)` rows."""
    results = []
    for case in cases:
        if tag and tag not in case.tags:
            continue
        if case.skip:
            results.append((case, "skip", case.skip))
            continue
        if case.repeat > 1:
            results.append(await _run_repeated(case, backend))
            continue
        try:
            problems = check(case, await backend.run_case(case))
        except Exception as exc:  # noqa: BLE001 — a crash is a failure, never a pass
            results.append((case, "error", repr(exc)))
            continue
        results.append((case, "fail" if problems else "pass", "; ".join(problems)))
    return results
