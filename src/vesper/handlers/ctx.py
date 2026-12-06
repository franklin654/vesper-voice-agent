"""Per-turn state (`Turn`) and handler execution context (`HandlerContext`).

Layer:
    Handlers / Context. Provides the mutable `Turn` dataclass shared across
    router, `Dispatcher`, and `AgentBackend`, and the `HandlerContext` passed
    as `ctx` to every handler's `run(ctx, **args)`.

Boundaries:
    - Lightweight context container and prompt helpers only; must not import
      desktop backends, SQLite, or LangChain.
    - `Turn.audio_pcm` is excluded from `repr` (`repr=False`) so raw audio
      samples are never accidentally logged.

Feature flags:
    - None.

Concurrency:
    - One `Turn` and one `HandlerContext` per handler call on the daemon's
      single `asyncio` event loop.

Invariants:
    - `Turn.session_id` defaults to `Turn.id` when not provided.
    - `HandlerContext.confirm()`, `select()`, and `ask()` forward the bound
      `asyncio.Timeout` (`_timeout_cm`) to `Prompts.open()` so the handler's
      execution timeout is paused while waiting for the human.

Failure modes:
    - Prompt cancellation propagates `PromptAborted` to `Dispatcher.call()`.

Side effects:
    - Prompt helpers emit protocol events and transition `StateMachine` via
      `Prompts.open()`.

References:
    - Phase 2 Guide v2.0.6 (§1), ADR 0005 (`Turn.audio_pcm`).
"""

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from ..bus import EventBus
from ..trace import Trace


@dataclass
class Turn:
    """Mutable per-turn context shared across router, dispatcher, and agent."""

    id: str
    session_id: str = ""
    profile: str = "core"
    source: str = "typed"
    utterance: str = ""
    saw_untrusted: bool = False
    last_summary: str = ""
    trace: Trace | None = None
    audio_pcm: Any = field(default=None, repr=False)

    def __post_init__(self) -> None:
        """Default `session_id` to `id` when no session was supplied."""
        if not self.session_id:
            self.session_id = self.id


class HandlerContext:
    """Passed as the first argument (`ctx`) to every handler's `run(ctx, **args)`."""

    def __init__(
        self,
        *,
        turn: Turn,
        prompts: Any,
        bus: EventBus,
        clock: Callable[[], datetime] | None = None,
        handler: Any = None,
        confirm_s: float = 15.0,
        select_s: float = 15.0,
        ask_s: float = 15.0,
    ):
        """Initialise execution context with prompt timeout defaults (in seconds)."""
        self.turn = turn
        self.prompts = prompts
        self.bus = bus
        self._clock = clock
        self.handler = handler
        self._confirm_s = confirm_s
        self._select_s = select_s
        self._ask_s = ask_s
        self._timeout_cm: asyncio.Timeout | None = None

    def bind_timeout(self, cm: asyncio.Timeout) -> None:
        """Attach the active `asyncio.timeout` context manager so prompts can pause it."""
        self._timeout_cm = cm

    def now(self) -> datetime:
        """Return the current timezone-aware local datetime (or injected `clock()`)."""
        return self._clock() if self._clock is not None else datetime.now().astimezone()

    async def confirm(
        self,
        text: str,
        *,
        risk: str | None = None,
        expires_s: float | None = None,
    ) -> bool:
        """Ask the user to confirm `text`; returns `True` only on explicit confirmation.

        Defaults `expires_s` to `prompts.confirm_s` (seconds). Timeout or
        unrecognised speech returns `False`.
        """
        use_risk = risk or (self.handler.risk if self.handler is not None else "safe")
        ans = await self.prompts.open(
            "confirm",
            self.turn.id,
            text,
            expires_s=self._confirm_s if expires_s is None else expires_s,
            risk=use_risk,
            timeout_cm=self._timeout_cm,
        )
        return ans is True

    async def select(
        self,
        text: str,
        options: list[dict[str, Any]],
        *,
        expires_s: float | None = None,
    ) -> Any:
        """Present numbered `options` and return the chosen option dict, or `None` on cancel/timeout.

        Defaults `expires_s` to `prompts.select_s` (seconds).
        """
        return await self.prompts.open(
            "select",
            self.turn.id,
            text,
            options=options,
            expires_s=self._select_s if expires_s is None else expires_s,
            timeout_cm=self._timeout_cm,
        )

    async def ask(
        self,
        question: str,
        *,
        expires_s: float | None = None,
    ) -> str | None:
        """Ask a short free-text follow-up question; returns the reply or `None` on timeout.

        Defaults `expires_s` to `timeouts.follow_up_s` (seconds).
        """
        return await self.prompts.open(
            "ask",
            self.turn.id,
            question,
            expires_s=self._ask_s if expires_s is None else expires_s,
            timeout_cm=self._timeout_cm,
        )
