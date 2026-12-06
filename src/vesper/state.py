"""Authoritative daemon `StateMachine` and legal transition table (`LEGAL`).

Layer:
    Daemon / State. Tracks the daemon's single active `State` (`IDLE`,
    `LISTENING`, `THINKING`, `AWAITING_REPLY`, `COMMAND_SESSION`,
    `CONVERSATION`), validates transitions against `LEGAL`, and emits
    `EventType.STATE` on `EventBus` for every change.

Boundaries:
    - State validation and event emission only; does not own tasks or audio
      draining.

Feature flags:
    - `State.CONVERSATION` is in `LEGAL` but only entered when
      `features.conversation` is enabled.

Concurrency:
    - Mutated strictly on the daemon's single `asyncio` event loop.

Invariants:
    - Returning to `State.IDLE` (`force_idle()`) is always legal from any
      state (used in `finally` blocks so the daemon can never get stuck).
    - Re-setting the current state is an idempotent no-op.

Failure modes:
    - Illegal non-`IDLE` transitions raise `RuntimeError`.

Side effects:
    - Emits `EventType.STATE` on `EventBus`.

References:
    - Design v2.0.6 (State machine), Phase 2 Guide v2.0.6 (§1, §11).
"""

from .bus import EventBus
from .protocol import State, state_event

LEGAL = {
    State.IDLE: {
        State.LISTENING,
        State.THINKING,
        State.COMMAND_SESSION,
        State.CONVERSATION,
    },  # THINKING directly for typed text
    State.LISTENING: {
        State.THINKING,
        State.COMMAND_SESSION,
        State.CONVERSATION,
        State.IDLE,
    },  # speech, transcription and hand-off all count as LISTENING
    State.THINKING: {
        State.AWAITING_REPLY,
        State.COMMAND_SESSION,
        State.CONVERSATION,
        State.IDLE,
    },
    State.AWAITING_REPLY: {
        State.THINKING,
        State.COMMAND_SESSION,
        State.CONVERSATION,
        State.IDLE,
    },
    State.COMMAND_SESSION: {
        State.LISTENING,
        State.THINKING,
        State.IDLE,
    },
    State.CONVERSATION: {
        State.LISTENING,
        State.THINKING,
        State.IDLE,
    },
}


class StateMachine:
    """Enforces `LEGAL` daemon state transitions and emits `EventType.STATE`."""

    def __init__(self, bus: EventBus):
        """Initialise the state machine in `State.IDLE` attached to `bus`."""
        self.bus, self._state = bus, State.IDLE

    def get(self) -> str:
        """Return the current state's wire string value (e.g. `"IDLE"`)."""
        return self._state.value

    def set(self, new: State, turn_id: str | None = None, reason: str = "") -> None:
        """Transition to `new` if legal, emitting `state_event(new, turn_id, reason)`.

        Raises:
            RuntimeError: If `new` is not `State.IDLE` and not in `LEGAL[current]`.
        """
        if new == self._state:
            return
        if new is not State.IDLE and new not in LEGAL[self._state]:
            raise RuntimeError(f"illegal transition {self._state} -> {new}")
        self._state = new
        self.bus.emit(state_event(new, turn_id, reason))

    def force_idle(self, turn_id: str | None = None) -> None:
        """Always allowed. Used from `finally` blocks."""
        self.set(State.IDLE, turn_id)
