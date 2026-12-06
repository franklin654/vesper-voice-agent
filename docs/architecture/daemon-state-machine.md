# Daemon State Machine

Derived from `src/vesper/state.py` (`LEGAL`, `StateMachine`), `src/vesper/session.py`, `src/vesper/supervisor.py`, and `src/vesper/prompts.py`.

Every state change is validated against `LEGAL` on the daemon's single `asyncio` event loop and broadcast via `EventBus.emit(state_event(new, turn_id, reason))`.

```mermaid
stateDiagram-v2
    [*] --> IDLE

    IDLE --> LISTENING: wake_detected / push_to_talk
    IDLE --> THINKING: submit_text (typed)
    IDLE --> COMMAND_SESSION: start_command_session (features.command_session)
    IDLE --> CONVERSATION: on_turn_done (features.conversation only)

    LISTENING --> THINKING: transcript_final -> Supervisor.start_text_turn
    LISTENING --> COMMAND_SESSION: command session loop
    LISTENING --> CONVERSATION: conversation window
    LISTENING --> IDLE: no_speech / cancelled / error (force_idle)

    THINKING --> AWAITING_REPLY: ask_user / confirm / select / ask
    THINKING --> COMMAND_SESSION: rest_state() == COMMAND_SESSION
    THINKING --> CONVERSATION: rest_state() == CONVERSATION
    THINKING --> IDLE: answer / error / timeout (finally)

    AWAITING_REPLY --> THINKING: reply / confirm / select / timeout / prompt_closed
    AWAITING_REPLY --> COMMAND_SESSION: rest_state()
    AWAITING_REPLY --> CONVERSATION: rest_state()
    AWAITING_REPLY --> IDLE: cancel_turn / force_idle

    COMMAND_SESSION --> LISTENING: next utterance (command_idle_s)
    COMMAND_SESSION --> THINKING: typed submit_text
    COMMAND_SESSION --> IDLE: exit phrase / idle timeout / 10 min cap / end_command_session

    CONVERSATION --> LISTENING: follow-up window (conversation_idle_s)
    CONVERSATION --> THINKING: typed submit_text
    CONVERSATION --> IDLE: silence / exit phrase / cancel
```

## Key invariants in code

- **Universal `force_idle()`:** `StateMachine.set()` always permits transitioning to `State.IDLE` from any state, even if omitted from `LEGAL`, so `Supervisor` and `Session` `finally` blocks can never leave the daemon wedged.
- **Shared `AWAITING_REPLY` state:** Both LangGraph `ask_user` interrupts (`Supervisor._ask`) and mid-turn handler/router prompts (`Prompts.open`) reuse `State.AWAITING_REPLY`; `Prompts.open` sets `state_changed.reason` to `"confirm"`, `"select"`, or `"ask"`.
- **Feature-flagged states:** `State.CONVERSATION` is present in `LEGAL` and `protocol.State`, but `Session.on_turn_done()` returns immediately unless `features.conversation` is `True` (default `False`). `State.COMMAND_SESSION` requires `features.command_session` (default `True`) and enforces `session.command_idle_s` (`20.0` s) and `session.command_max_s` (`600.0` s).
