"""Reminder and countdown timer handlers backed by `Prefs`, `timeparse`, `JobStore`, and `JobRunner`.

Layer:
    Handlers / Scheduler. Registers `reminder.create` (model name
    `set_reminder`), `timer.set`, `reminder.list`, `reminder.cancel`,
    `reminder.ack`, and `reminder.snooze`.

Boundaries:
    - Model-facing `args_model` classes and `Handler.description` strings are
      guarded by `tests/test_tool_descriptions_snapshot.py`; do not edit them.
    - Never invoke handlers directly; execute through `Dispatcher.call()`.

Feature flags:
    - Gated by `features.scheduler` (replaces `reminder.create_placeholder`).

Concurrency:
    - Async handlers on the daemon's `asyncio` event loop; every mutating
      operation calls `runner.wake()` so `JobRunner` recomputes its next sleep.

Invariants:
    - `reminder.create` parses the user's raw time phrase via `parse_when()`,
      asks and saves missing `time_word.*` preferences via `ctx.ask()`, and
      always confirms the readback via `ctx.confirm(..., risk="reversible")`
      before creating the job.
    - `reminder.create` and `timer.set` return `Inverse("reminder.cancel", ...)`
      so newly created reminders and timers are undoable.
    - `reminder.list` is `risk="safe"`, `read_only=True`; `reminder.ack` is
      `risk="safe"`, `read_only=False`; create/timer/cancel/snooze are
      `risk="reversible"`.

Failure modes:
    - Unparseable times, declined confirmations, or inactive job IDs return
      `Result.error_(...)`.

Side effects:
    - Persists jobs and `time_word.*` preferences in `vesper.db` and wakes
      `JobRunner`.

References:
    - Design v2.0.6 (Scheduler), Phase 2 Guide v2.0.6 (§8).
"""

import hashlib
import json
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field

from ..sched.prefs import Prefs
from ..sched.runner import JobRunner
from ..sched.store import Job, JobStore
from ..sched.timeparse import (
    NeedsPreference,
    Parsed,
    Unparseable,
    format_readback,
    parse_clock_reply,
    parse_when,
)
from .ctx import HandlerContext
from .registry import Handler, Registry
from .result import Inverse, Result


def _local_tz_name(now: datetime, default_tz: str = "Asia/Kolkata") -> str:
    if isinstance(now.tzinfo, ZoneInfo):
        return now.tzinfo.key
    return default_tz


def _format_clock_12h(hhmm: str) -> str:
    hr_s, mn_s = hhmm.split(":")
    hr, mn = int(hr_s), int(mn_s)
    h12 = hr % 12 or 12
    ampm = "AM" if hr < 12 else "PM"
    return f"{h12}:{mn:02d} {ampm}"


def _format_duration_spoken(seconds: float) -> str:
    total = round(seconds)
    hrs, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    parts: list[str] = []
    if hrs:
        parts.append(f"{hrs} {'hour' if hrs == 1 else 'hours'}")
    if mins:
        parts.append(f"{mins} {'minute' if mins == 1 else 'minutes'}")
    if secs and not hrs:
        parts.append(f"{secs} {'second' if secs == 1 else 'seconds'}")
    return " ".join(parts) or "0 seconds"


class _CreateReminderArgs(BaseModel):
    when: str = Field(
        ...,
        description=(
            "Pass the user's own words for the time (for example 'tomorrow morning', "
            "'in ten minutes', 'friday at 5 pm'). Do not convert it to a date or an hour yourself."
        ),
    )
    text: str = Field(..., description="What to remind the user about.")


class _SetTimerArgs(BaseModel):
    duration_s: float = Field(..., gt=0, description="Timer duration in seconds.")
    label: str = Field(default="Timer", description="Optional label for the timer.")


class _JobIdOptionalArgs(BaseModel):
    job_id: str | None = Field(
        default=None, description="Optional reminder/timer job ID."
    )


class _SnoozeArgs(BaseModel):
    minutes: int = Field(
        default=10, ge=1, le=24 * 60, description="Snooze duration in minutes."
    )
    job_id: str | None = Field(default=None, description="Optional reminder job ID.")


async def _pick_job(
    ctx: HandlerContext, jobs: list[Job], prompt_text: str, tz_name: str
) -> Job | None:
    if not jobs:
        return None
    if len(jobs) == 1:
        return jobs[0]
    tz_obj = ZoneInfo(tz_name)
    options = [
        {
            "n": i,
            "id": j.id,
            "value": j.id,
            "label": f"{j.text} ({format_readback(j.due_at_utc.astimezone(tz_obj))})",
        }
        for i, j in enumerate(jobs[:8], 1)
    ]
    picked = await ctx.select(options, prompt_text)
    if picked is None:
        return None
    pid = picked.get("value", picked.get("id")) if isinstance(picked, dict) else picked
    return next((j for j in jobs if j.id == pid), None)


def register_reminder_handlers(
    registry: Registry,
    prefs: Prefs,
    store: JobStore,
    runner: JobRunner,
    *,
    default_tz: str = "Asia/Kolkata",
    effects: list[str] | None = None,
) -> None:
    """Register Step 8 reminder & timer handlers (replacing `reminder.create_placeholder`)."""

    async def reminder_create(ctx: HandlerContext, when: str, text: str) -> Result:
        clean_text = text.strip()
        if not clean_text:
            return Result.error_("What should I remind you about?")

        now = ctx.now()
        tz_name = _local_tz_name(now, default_tz)
        prefs_map = await prefs.as_dict()
        outcome = parse_when(when, now, tz_name, prefs_map)

        pref_note = ""
        if isinstance(outcome, NeedsPreference):
            word = outcome.word
            reply = await ctx.ask(f"What time do you mean by {word}?")
            if not reply:
                return Result.error_(
                    f"Reminder not set because no time was given for {word}."
                )
            clock_hhmm = parse_clock_reply(reply, word)
            if clock_hhmm is None:
                return Result.error_(
                    f"Reminder not set because I couldn't parse {reply!r} as a time for {word}."
                )
            await prefs.set(f"time_word.{word}", clock_hhmm, "user_answer")
            pref_note = f"Okay, {word} means {_format_clock_12h(clock_hhmm)}. "
            prefs_map[f"time_word.{word}"] = clock_hhmm
            outcome = parse_when(when, now, tz_name, prefs_map)

        if isinstance(outcome, Unparseable):
            return Result.error_(f"Not saved: {outcome.reason}.")

        assert isinstance(outcome, Parsed)
        readback = format_readback(outcome.due_at)
        confirm_prompt = f"Reminder for {readback}: {clean_text}. Confirm?"
        if not await ctx.confirm(confirm_prompt, risk="reversible"):
            return Result.error_("Reminder not confirmed.")

        payload_hash = hashlib.sha256(
            json.dumps(
                {"text": clean_text, "due": outcome.due_at.isoformat()}, sort_keys=True
            ).encode("utf-8")
        ).hexdigest()[:16]
        approval = {
            "by": "user",
            "at": now.isoformat(timespec="seconds"),
            "readback": readback,
            "payload_hash": payload_hash,
        }
        job, _created = await store.create(
            due_at=outcome.due_at,
            tz=tz_name,
            text=clean_text,
            kind="reminder",
            turn_id=ctx.turn.id,
            utterance=ctx.turn.utterance,
            approval=approval,
        )
        runner.wake()
        if effects is not None:
            effects.append("reminder.create")
        return Result(
            ok=True,
            data={
                "job_id": job.id,
                "text": clean_text,
                "due_at_utc": job.due_at_utc.isoformat(timespec="seconds"),
                "readback": readback,
            },
            summary=f"{pref_note}Reminder set for {readback}: {clean_text}.",
            inverse=Inverse("reminder.cancel", {"job_id": job.id}),
        )

    async def timer_set(
        ctx: HandlerContext, duration_s: float, label: str = "Timer"
    ) -> Result:
        if duration_s < 1:
            return Result.error_("Timer duration must be at least 1 second.")
        now = ctx.now()
        tz_name = _local_tz_name(now, default_tz)
        due = now + timedelta(seconds=float(duration_s))
        clean_label = label.strip() or "Timer"
        job, _created = await store.create(
            due_at=due,
            tz=tz_name,
            text=clean_label,
            kind="timer",
            turn_id=ctx.turn.id,
            utterance=ctx.turn.utterance,
        )
        runner.wake()
        spoken = _format_duration_spoken(duration_s)
        summary = (
            f"Timer set for {spoken}."
            if clean_label.lower() == "timer"
            else f"{clean_label} timer set for {spoken}."
        )
        return Result(
            ok=True,
            data={
                "job_id": job.id,
                "duration_s": duration_s,
                "label": clean_label,
                "due_at_utc": job.due_at_utc.isoformat(timespec="seconds"),
            },
            summary=summary,
            inverse=Inverse("reminder.cancel", {"job_id": job.id}),
        )

    async def reminder_list(ctx: HandlerContext) -> Result:
        active = await store.list_active()
        if not active:
            return Result(
                ok=True,
                data={"reminders": []},
                summary="You have no upcoming reminders.",
            )
        tz_name = _local_tz_name(ctx.now(), default_tz)
        tz_obj = ZoneInfo(tz_name)
        items = [
            {
                "id": j.id,
                "kind": j.kind,
                "status": j.status,
                "text": j.text,
                "due": format_readback(j.due_at_utc.astimezone(tz_obj)),
                "due_at_utc": j.due_at_utc.isoformat(timespec="seconds"),
            }
            for j in active
        ]
        lines = [f"{it['text']} at {it['due']}" for it in items[:5]]
        extra = f" and {len(items) - 5} more" if len(items) > 5 else ""
        return Result(
            ok=True,
            data={"reminders": items},
            summary=f"Upcoming reminders: {'; '.join(lines)}{extra}.",
        )

    async def reminder_cancel(ctx: HandlerContext, job_id: str | None = None) -> Result:
        target: Job | None = None
        if job_id is not None:
            target = await store.get(job_id)
            if target is None or target.status not in ("armed", "awaiting_ack"):
                return Result.error_("That reminder is no longer active.")
        else:
            active = await store.list_active()
            if not active:
                return Result.error_("You have no active reminders to cancel.")
            tz_name = _local_tz_name(ctx.now(), default_tz)
            target = await _pick_job(ctx, active, "Which reminder to cancel?", tz_name)
            if target is None:
                return Result.error_("Cancelled.")
        ok = await store.cancel(target.id)
        if not ok:
            return Result.error_("That reminder is no longer active.")
        runner.wake()
        return Result(
            ok=True,
            data={"job_id": target.id},
            summary=f"Cancelled reminder: {target.text}.",
        )

    async def reminder_ack(ctx: HandlerContext, job_id: str | None = None) -> Result:
        target: Job | None = None
        if job_id is not None:
            target = await store.get(job_id)
        else:
            pending = await store.list_awaiting_ack()
            if not pending:
                return Result.error_("No reminder is waiting for acknowledgement.")
            tz_name = _local_tz_name(ctx.now(), default_tz)
            target = await _pick_job(
                ctx, pending, "Which reminder to acknowledge?", tz_name
            )
            if target is None:
                return Result.error_("Cancelled.")
        if target is None or not await store.ack(target.id):
            return Result.error_("That reminder is no longer pending.")
        runner.wake()
        return Result(
            ok=True,
            data={"job_id": target.id},
            summary=f"Acknowledged: {target.text}.",
        )

    async def reminder_snooze(
        ctx: HandlerContext, minutes: int = 10, job_id: str | None = None
    ) -> Result:
        target: Job | None = None
        if job_id is not None:
            target = await store.get(job_id)
        else:
            pending = await store.list_awaiting_ack()
            if not pending:
                return Result.error_("No reminder is waiting to be snoozed.")
            tz_name = _local_tz_name(ctx.now(), default_tz)
            target = await _pick_job(ctx, pending, "Which reminder to snooze?", tz_name)
            if target is None:
                return Result.error_("Cancelled.")
        if target is None:
            return Result.error_("That reminder is no longer pending.")
        new_due = ctx.now() + timedelta(minutes=minutes)
        if not await store.snooze(target.id, new_due):
            return Result.error_("That reminder is no longer pending.")
        runner.wake()
        unit = "minute" if minutes == 1 else "minutes"
        return Result(
            ok=True,
            data={
                "job_id": target.id,
                "minutes": minutes,
                "due_at_utc": new_due.isoformat(timespec="seconds"),
            },
            summary=f"Snoozed {target.text} for {minutes} {unit}.",
        )

    registry.register(
        Handler(
            id="reminder.create",
            risk="reversible",
            read_only=False,
            agent_visible=True,
            model_name="set_reminder",
            description=(
                "Create a reminder. Pass the user's own words for the time "
                "(for example 'tomorrow morning', 'in ten minutes', 'friday at 5 pm'). "
                "Do not convert it to a date or an hour yourself."
            ),
            args_model=_CreateReminderArgs,
            run=reminder_create,
        )
    )
    registry.register(
        Handler(
            id="timer.set",
            risk="reversible",
            read_only=False,
            agent_visible=True,
            description="Set a countdown timer for a duration in seconds.",
            args_model=_SetTimerArgs,
            run=timer_set,
        )
    )
    registry.register(
        Handler(
            id="reminder.list",
            risk="safe",
            read_only=True,
            agent_visible=True,
            description="List active upcoming reminders and timers.",
            run=reminder_list,
        )
    )
    registry.register(
        Handler(
            id="reminder.cancel",
            risk="reversible",
            read_only=False,
            agent_visible=True,
            description="Cancel an active reminder or timer.",
            args_model=_JobIdOptionalArgs,
            run=reminder_cancel,
        )
    )
    registry.register(
        Handler(
            id="reminder.ack",
            risk="safe",
            read_only=False,
            agent_visible=True,
            description="Acknowledge a fired reminder.",
            args_model=_JobIdOptionalArgs,
            run=reminder_ack,
        )
    )
    registry.register(
        Handler(
            id="reminder.snooze",
            risk="reversible",
            read_only=False,
            agent_visible=True,
            description="Snooze a fired reminder for a number of minutes.",
            args_model=_SnoozeArgs,
            run=reminder_snooze,
        )
    )
