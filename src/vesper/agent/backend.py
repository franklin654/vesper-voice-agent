"""Text-in, protocol-events-out contract for Vesper's agent backends.

Layer:
    Agent / Boundary. Defines the `AgentBackend` protocol consumed by
    `Supervisor` and implemented by `LangChainBackend` and `CompositeBackend`
    (which wraps the deterministic router in front of an `AgentBackend`).

Boundaries:
    - Pure `typing.Protocol` definition; must not import LangChain, LangGraph,
      OpenAI, audio, STT, or desktop backend modules.
    - Audio capture, wake-word detection, and speech-to-text stay outside this
      boundary: backends receive plain text only.

Feature flags:
    - None. All turns pass through an `AgentBackend` implementation.

Concurrency:
    - Async-only contract executed on the daemon's single `asyncio` event loop.
      Implementations must use async streaming/checkpointing (`.astream()`,
      `.ainvoke()`, `.aget_state()`) and never block the event loop with
      synchronous model calls.

Invariants:
    - At most one active run per conversation thread (`session_id` /
      `thread_id`): `run()` must refuse to start a new turn while a previous
      question (`pending_question(thread_id)`) is still unanswered.
    - Every paused turn (`EventType.ASK_USER`) is resumed via `resume()`, even
      on timeout or daemon restart (with `reply=None`), so threads are never
      left permanently parked.
    - Implementations yield `vesper.protocol.Event` values only; framework
      message or interrupt types must never leak across this boundary.

Failure modes:
    - Recoverable backend errors (such as a local `llama-server` connection or
      timeout failure) should be yielded as `EventType.ERROR` events rather
      than crashing the stream.
    - Any uncaught exception or turn timeout is caught by `Supervisor`, which
      emits an `EventType.ERROR` and returns the daemon to `State.IDLE` (or
      the active rest state) in its `finally` block.

Side effects:
    - None in this module (protocol definition only).

References:
    - Design v2.0.6 (`AgentBackend`), Phase 1 Step 7 Guide v1.2, Phase 2 Guide
      v2.0.6 (§1, `CompositeBackend`), ADR 0001.
"""

from collections.abc import AsyncIterator
from typing import Any, Protocol

from ..protocol import Event


class AgentBackend(Protocol):
    """Protocol for text-in, protocol-events-out turn execution.

    `Supervisor` drives every turn through this interface without knowing
    whether the backend is a single LLM agent (`LangChainBackend`), a tiered
    router wrapping an agent (`CompositeBackend`), or a test double.

    Implementer guarantees:
        - **Async only:** `run`, `resume`, and `pending_question` must never
          block the `asyncio` event loop.
        - **Protocol isolation:** Yield only `Event` objects (`TOKEN`,
          `TOOL_STARTED`, `TOOL_FINISHED`, `ASK_USER`, `ANSWER`, `ERROR`, or
          router/dispatcher events).
        - **Single active turn per thread:** Raise `RuntimeError` from `run`
          if `pending_question(thread_id)` is non-`None`.
        - **Safe timeout resume:** `resume(..., reply=None)` must unblock a
          paused interrupt (for example via a `respond` decision carrying a
          timeout note) so the thread can finish cleanly.
        - **Terminal event:** Each completed turn yields either `ASK_USER`
          (pausing for a reply), `ANSWER`, or `ERROR`.

    Example:
        ```python
        class EchoBackend:
            async def run(
                self,
                turn_id: str,
                user_text: str,
                *,
                session_id: str | None = None,
                turn: Any = None,
            ) -> AsyncIterator[Event]:
                yield Event(type=EventType.ANSWER, data={"text": user_text})

            async def resume(
                self,
                turn_id: str,
                reply: str | None,
                *,
                session_id: str | None = None,
            ) -> AsyncIterator[Event]:
                yield Event(type=EventType.ANSWER, data={"text": reply or ""})

            async def pending_question(self, thread_id: str) -> str | None:
                return None
        ```
    """

    def run(
        self,
        turn_id: str,
        user_text: str,
        *,
        session_id: str | None = None,
        turn: Any = None,
    ) -> AsyncIterator[Event]:
        """Start a turn for `user_text` and stream protocol events.

        Args:
            turn_id: Unique identifier for the current turn.
            user_text: Plain-text utterance from STT or typed input.
            session_id: Conversation thread identifier; implementations fall
                back to `turn.session_id` or `turn_id` when omitted.
            turn: Optional `vesper.handlers.ctx.Turn` carrying trace marks,
                utterance source, and audio metadata for downstream handlers.

        Yields:
            Protocol `Event` objects until the turn finishes (`ANSWER` /
            `ERROR`) or pauses for user input (`ASK_USER`).

        Raises:
            RuntimeError: If an unanswered question is still pending on the
                target thread.
        """
        ...

    def resume(
        self,
        turn_id: str,
        reply: str | None,
        *,
        session_id: str | None = None,
    ) -> AsyncIterator[Event]:
        """Resume a turn paused on an `EventType.ASK_USER` interrupt.

        Args:
            turn_id: Identifier of the paused turn.
            reply: The user's reply text, or `None` when the follow-up timed
                out (`timeouts.follow_up_s`) or during daemon start-up
                recovery.
            session_id: Conversation thread identifier matching the paused
                turn; falls back to the stored turn session or `turn_id`.

        Yields:
            Protocol `Event` objects until the resumed turn finishes or pauses
            again.
        """
        ...

    async def pending_question(self, thread_id: str) -> str | None:
        """Return the active `ask_user` question for `thread_id`, if any.

        Args:
            thread_id: Conversation session / checkpoint thread identifier.

        Returns:
            The pending question text if the thread is currently paused on an
            interrupt, otherwise `None`.
        """
        ...
