"""Versioned local wire protocol models and event constructors.

Layer:
    Core / Protocol. Shared across the daemon, `EventBus`, `StateMachine`,
    `Supervisor`, router, `AgentBackend`, and all thin clients (`vesperctl`,
    popup, TUI).

Boundaries:
    - Pure data definitions and stateless event factory helpers only. Must not
      import I/O, FastAPI, LangChain, Qt, audio, or desktop backend modules.
    - Class docstrings on `State`, `EventType`, `Event`, `CommandType`, and
      `Command` are intentionally omitted because Pydantic exports class
      docstrings into `docs/protocol.schema.json`. Developer notes for those
      types live here and in inline comments.

Feature flags:
    - None for the module itself. `State.CONVERSATION` is defined in `State`
      but is never entered unless `features.conversation` is enabled.

Concurrency:
    - Stateless value types and constructors; safe to call on the daemon's
      single `asyncio` event loop.

Invariants:
    - Every `Event` carries `v == PROTOCOL_VERSION` (currently `2`), a
      monotonic `seq` assigned by `EventBus.emit` (defaults to `0` prior to
      emission), an `EventType`, an optional `turn_id`, and a `data` payload
      dict.
    - Adding new `EventType` / `CommandType` members or optional payload keys
      is backwards-compatible. Renaming or removing members requires bumping
      `PROTOCOL_VERSION` and regenerating `docs/protocol.schema.json` via
      `scripts/export_schema.py`.
    - `State`, `EventType`, and `CommandType` are the single source of truth
      for wire string literals across the codebase.

Failure modes:
    - Malformed client command frames raise `pydantic.ValidationError` at the
      WebSocket boundary in `vesper.api`, which emits an `EventType.ERROR`
      frame rather than crashing the daemon.

Side effects:
    - None.

References:
    - Design v2.0.6 (Protocol & Local API), Phase 2 Guide v2.0.6 (§1).
"""

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

PROTOCOL_VERSION = 2


class State(StrEnum):  # noqa: D101  # wire-schema: see docs/docstring-conventions.md
    IDLE = "IDLE"
    LISTENING = "LISTENING"
    THINKING = "THINKING"
    AWAITING_REPLY = "AWAITING_REPLY"
    COMMAND_SESSION = "COMMAND_SESSION"
    CONVERSATION = "CONVERSATION"  # never entered unless features.conversation is on


class EventType(StrEnum):  # noqa: D101  # wire-schema: see docs/docstring-conventions.md
    # Names follow Design v2.0.6 + Phase 2 Guide v2.0.6 protocol table.
    STATE = "state_changed"  # data: {state, reason}
    WAKE = "wake_detected"  # data: {score, threshold, source: "wake"|"ptt"|"hotkey"}
    PARTIAL = "transcript_partial"  # data: {text, source: "cloud"|"local"}
    FINAL = "transcript_final"  # data: {text, source}
    ROUTE_DECISION = "route_decision"  # data: {tier, intent, confidence}
    TOKEN = "token"  # data: {text}  streaming answer text
    TOOL_STARTED = "tool_started"  # data: {tool, args_summary}
    TOOL_FINISHED = "tool_finished"  # data: {tool, ok, result_summary}
    ASK_USER = "ask_user"  # data: {prompt_id?, question, timeout}
    CANDIDATES = "candidates"  # data: {prompt_id, items, text, expires_s}
    CONFIRM_REQUEST = "confirm_request"  # data: {prompt_id, text, risk, expires_s}
    PROMPT_CLOSED = "prompt_closed"  # data: {prompt_id, outcome}
    ACTION_DONE = "action_done"  # data: {summary, undo_id}
    REMINDER_FIRED = "reminder_fired"  # data: {job_id, text, late}
    ANSWER = "answer"  # data: {text}
    ERROR = "error"  # data: {code, message, recoverable}
    HEALTH = "health"  # data: {component, status}
    TRACE = "trace"  # data: {marks: {name: ms}, meta: {...}}


class Event(BaseModel):  # noqa: D101  # wire-schema: see docs/docstring-conventions.md
    v: int = PROTOCOL_VERSION
    seq: int = 0  # set by the bus
    type: EventType
    turn_id: str | None = None
    data: dict[str, Any] = Field(default_factory=dict)


class CommandType(StrEnum):  # noqa: D101  # wire-schema: see docs/docstring-conventions.md
    SUBMIT_TEXT = (
        "submit_text"  # data: {text}. Typed input; while AWAITING_REPLY it is the reply
    )
    PUSH_TO_TALK = "push_to_talk"  # data: {action: "start"|"stop"|"toggle"}
    CANCEL_TURN = "cancel_turn"  # abandon the current turn
    CONFIRM = "confirm"  # data: {prompt_id?}
    DENY = "deny"  # data: {prompt_id?}
    SELECT_CANDIDATE = "select_candidate"  # data: {prompt_id?, n?, id?}
    UNDO = "undo"  # undo the latest reversible action in the current session
    ACK_REMINDER = "ack_reminder"  # data: {job_id?}
    SNOOZE = "snooze"  # data: {job_id?, minutes}
    NEW_SESSION = "new_session"  # start a fresh conversation session
    START_COMMAND_SESSION = "start_command_session"
    END_COMMAND_SESSION = "end_command_session"


class Command(BaseModel):  # noqa: D101  # wire-schema: see docs/docstring-conventions.md
    v: int = PROTOCOL_VERSION
    type: CommandType
    data: dict[str, Any] = Field(default_factory=dict)


def error(
    turn_id: str | None, code: str, message: str = "", recoverable: bool = True
) -> Event:
    """Build an `EventType.ERROR` event for a turn or daemon-level fault.

    Args:
        turn_id: Active turn identifier, or `None` for daemon-level errors.
        code: Short machine-readable error code (e.g. `"model_unavailable"`,
            `"turn_timeout"`).
        message: Human-readable explanation suitable for display or speech.
        recoverable: Whether the daemon remains healthy and ready for further
            turns.

    Returns:
        An `Event` with `seq=0` ready to pass to `EventBus.emit`.
    """
    return Event(
        type=EventType.ERROR,
        turn_id=turn_id,
        data={"code": code, "message": message, "recoverable": recoverable},
    )


def state_event(state: State, turn_id: str | None = None, reason: str = "") -> Event:
    """Build an `EventType.STATE` event announcing a state-machine transition.

    Args:
        state: New daemon state.
        turn_id: Active turn identifier, if the transition belongs to a turn.
        reason: Optional context for the transition; for `State.AWAITING_REPLY`
            this carries the prompt kind (`"ask_user"`, `"confirm"`,
            `"select"`, or `"ask"`).

    Returns:
        An `Event` with `seq=0` ready to pass to `EventBus.emit`.
    """
    return Event(
        type=EventType.STATE,
        turn_id=turn_id,
        data={"state": state.value, "reason": reason},
    )


def route_decision(
    turn_id: str | None, tier: int, intent: str | None, confidence: float
) -> Event:
    """Build an `EventType.ROUTE_DECISION` event recording how a turn was routed.

    Args:
        turn_id: Active turn identifier.
        tier: Routing tier that handled or fell through the turn (`1` grammar,
            `2` semantic, `3` LLM agent).
        intent: Matched intent identifier, or `None` when falling through to
            the agent.
        confidence: Router confidence score in `[0.0, 1.0]`.

    Returns:
        An `Event` with `seq=0` ready to pass to `EventBus.emit`.
    """
    return Event(
        type=EventType.ROUTE_DECISION,
        turn_id=turn_id,
        data={"tier": tier, "intent": intent, "confidence": confidence},
    )


def confirm_request(
    turn_id: str | None,
    prompt_id: str,
    text: str,
    risk: str,
    expires_s: float,
) -> Event:
    """Build an `EventType.CONFIRM_REQUEST` event for a risky action prompt.

    Args:
        turn_id: Active turn identifier.
        prompt_id: Unique identifier correlating the matching `CONFIRM` /
            `DENY` command and `PROMPT_CLOSED` event.
        text: Human-readable description of the action awaiting confirmation.
        risk: Handler risk class (`"reversible"`, `"destructive"`, or
            `"privileged"`).
        expires_s: Prompt timeout in seconds (typically `prompts.confirm_s`).

    Returns:
        An `Event` with `seq=0` ready to pass to `EventBus.emit`.
    """
    return Event(
        type=EventType.CONFIRM_REQUEST,
        turn_id=turn_id,
        data={
            "prompt_id": prompt_id,
            "text": text,
            "risk": risk,
            "expires_s": expires_s,
        },
    )


def candidates_event(
    turn_id: str | None,
    prompt_id: str,
    items: list[dict[str, Any]],
    text: str,
    expires_s: float,
) -> Event:
    """Build an `EventType.CANDIDATES` event for disambiguation prompts.

    Args:
        turn_id: Active turn identifier.
        prompt_id: Unique identifier correlating the matching
            `SELECT_CANDIDATE` command and `PROMPT_CLOSED` event.
        items: Ordered candidate descriptors presented to the client for
            selection by 1-based index (`n`) or entity `id`.
        text: Prompt heading shown or spoken to the user.
        expires_s: Prompt timeout in seconds (typically `prompts.select_s`).

    Returns:
        An `Event` with `seq=0` ready to pass to `EventBus.emit`.
    """
    return Event(
        type=EventType.CANDIDATES,
        turn_id=turn_id,
        data={
            "prompt_id": prompt_id,
            "items": items,
            "text": text,
            "expires_s": expires_s,
        },
    )


def prompt_closed(turn_id: str | None, prompt_id: str, outcome: str) -> Event:
    """Build an `EventType.PROMPT_CLOSED` event closing an interactive prompt.

    Args:
        turn_id: Active turn identifier.
        prompt_id: Identifier of the prompt being closed.
        outcome: Resolution outcome (e.g. `"confirmed"`, `"denied"`,
            `"selected"`, `"timeout"`, `"cancelled"`).

    Returns:
        An `Event` with `seq=0` ready to pass to `EventBus.emit`.
    """
    return Event(
        type=EventType.PROMPT_CLOSED,
        turn_id=turn_id,
        data={"prompt_id": prompt_id, "outcome": outcome},
    )


def action_done(turn_id: str | None, summary: str, undo_id: int | None = None) -> Event:
    """Build an `EventType.ACTION_DONE` event after a handler succeeds.

    Args:
        turn_id: Active turn identifier.
        summary: Short user-facing description of the completed action.
        undo_id: SQLite `undo_log` row identifier if the action is reversible,
            otherwise `None`.

    Returns:
        An `Event` with `seq=0` ready to pass to `EventBus.emit`.
    """
    return Event(
        type=EventType.ACTION_DONE,
        turn_id=turn_id,
        data={"summary": summary, "undo_id": undo_id},
    )


def reminder_fired(job_id: str, text: str, late: bool = False) -> Event:
    """Build an `EventType.REMINDER_FIRED` event when a scheduled job fires.

    Args:
        job_id: Persistent job identifier from `sched.store`.
        text: Reminder message to surface to clients and notifications.
        late: `True` when the reminder fired after its scheduled due time
            (for example after sleep or daemon restart).

    Returns:
        An `Event` with `turn_id=None` and `seq=0` ready for `EventBus.emit`.
    """
    return Event(
        type=EventType.REMINDER_FIRED,
        turn_id=None,
        data={"job_id": job_id, "text": text, "late": late},
    )
