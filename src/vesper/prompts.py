"""Unified mid-turn interactive prompt controller (`confirm`, `select`, `ask`).

Layer:
    Core / Prompts (used by `Dispatcher`, `HandlerContext`, `vesper.api`, and
    `CompositeBackend`). Manages one active `PendingPrompt` at a time,
    emitting the matching protocol event, transitioning `StateMachine` to
    `State.AWAITING_REPLY`, accepting either spoken replies or structured
    client commands, and restoring `State.THINKING` on close.

Boundaries:
    - Vocabulary phrases live in `intents/prompts.yaml` (data); do not
      hard-code spoken confirmation words here.
    - Never executes handlers directly.

Feature flags:
    - None; always active.

Concurrency:
    - Async-only on the daemon's single `asyncio` event loop. When
      `listen_reply` is provided, spawns a child voice-listening task that
      races against structured client commands and `expires_s` timeout, and
      is always cancelled in `finally`.

Invariants:
    - At most one prompt may be open at a time (nested `open()` raises
      `RuntimeError`).
    - Pauses the caller's `asyncio.Timeout` (`timeout_cm`) while waiting for
      the human and reschedules the remaining budget in `finally`.
    - Timeout or unrecognised speech (after one retry) resolves to `None`,
      which always means `"no"` / cancel — never `"yes"`.
    - Always emits `EventType.PROMPT_CLOSED` in `finally`.

Failure modes:
    - Turn cancellation raises `PromptAborted` inside the awaiting handler.
    - Missing `intents/prompts.yaml` raises `FileNotFoundError` at init.

Side effects:
    - Emits `CONFIRM_REQUEST`, `CANDIDATES`, `ASK_USER`, and `PROMPT_CLOSED`
      events and mutates `StateMachine`.

References:
    - Design v2.0.6 (Confirmations & Disambiguation), Phase 2 Guide v2.0.6 (§1).
"""

import asyncio
import contextlib
import re
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .bus import EventBus
from .protocol import (
    Event,
    EventType,
    State,
    candidates_event,
    confirm_request,
    prompt_closed,
)
from .state import StateMachine

DEFAULT_VOCAB_PATH = Path(__file__).resolve().parents[2] / "intents" / "prompts.yaml"

_CLEAN_RE = re.compile(r"[^\w\s']")
_SELECT_NUM_RE = re.compile(
    r"^(?:number\s+|option\s+|item\s+|#)?(\d+)(?:st|nd|rd|th)?$"
)
_SELECT_LEAD_RE = re.compile(
    r"^(?:please|pick|select|choose|open|use|take|go\s+with|give\s+me|i\s+want|"
    r"i'll\s+take|the|number|option|item)\s+"
)
_SELECT_TAIL_RE = re.compile(r"\s+(?:please|thanks|thank\s+you|one)$")


class PromptAborted(Exception):
    """Raised inside a handler when a pending prompt is aborted by turn cancellation."""


def _clean_phrase(text: str) -> str:
    t = _CLEAN_RE.sub(" ", text.lower())
    return re.sub(r"\s+", " ", t).strip()


def load_prompt_vocab(path: Path | None = None) -> dict[str, Any]:
    """Load spoken confirm/select vocabulary YAML (default `intents/prompts.yaml`).

    Guards against YAML 1.1 parsing bare `yes:` / `no:` keys as booleans.

    Raises:
        FileNotFoundError: If the vocabulary file does not exist.
    """
    target = path or DEFAULT_VOCAB_PATH
    if not target.exists():
        raise FileNotFoundError(f"Missing prompt vocabulary file: {target}")
    data = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    # Guard against YAML 1.1 parsing bare `yes:`/`no:` mapping keys as booleans.
    confirm = data.get("confirm")
    if isinstance(confirm, dict):
        if True in confirm and "yes" not in confirm:
            confirm["yes"] = confirm.pop(True)
        if False in confirm and "no" not in confirm:
            confirm["no"] = confirm.pop(False)
    return data


@dataclass
class PendingPrompt:
    """In-flight interactive prompt awaiting a human reply (`expires_s` in seconds)."""

    id: str
    kind: str  # "confirm" | "select" | "ask"
    turn_id: str
    text: str
    options: list[dict[str, Any]] = field(default_factory=list)
    expires_s: float = 15.0
    future: asyncio.Future[Any] = field(
        default_factory=lambda: asyncio.get_running_loop().create_future()
    )


class Prompts:
    """Unified mid-turn prompt controller for confirm, select, and ask."""

    def __init__(
        self,
        bus: EventBus,
        state: StateMachine,
        *,
        vocab_path: Path | None = None,
        listen_reply: Callable[[str], Awaitable[str | None]] | None = None,
    ):
        """Initialise the prompt controller with `EventBus`, `StateMachine`, and vocabulary."""
        self.bus = bus
        self.state = state
        self._vocab = load_prompt_vocab(vocab_path)
        self._listen_reply = listen_reply
        self._active: PendingPrompt | None = None

    @property
    def active(self) -> PendingPrompt | None:
        """Return the currently open `PendingPrompt`, or `None`."""
        return self._active

    def has_pending(self, turn_id: str | None = None) -> bool:
        """Return `True` if an unresolved prompt is open (optionally matching `turn_id`)."""
        if self._active is None or self._active.future.done():
            return False
        return turn_id is None or self._active.turn_id == turn_id

    async def open(
        self,
        kind: str,
        turn_id: str,
        text: str,
        *,
        options: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
        expires_s: float = 15.0,
        risk: str = "safe",
        timeout_cm: asyncio.Timeout | None = None,
    ) -> Any:
        """Emit prompt event, set AWAITING_REPLY, wait for reply or timeout, restore THINKING.

        Returns the resolved value; on timeout returns None (which always means 'no'/cancel).
        Raises PromptAborted if the turn is cancelled while waiting.
        """
        if kind not in ("confirm", "select", "ask"):
            raise ValueError(f"unknown prompt kind {kind!r}")
        if self._active is not None and not self._active.future.done():
            raise RuntimeError(f"prompt already open for turn {self._active.turn_id!r}")

        opts = list(options)
        prompt = PendingPrompt(
            id=uuid.uuid4().hex[:10],
            kind=kind,
            turn_id=turn_id,
            text=text,
            options=opts,
            expires_s=expires_s,
        )
        self._active = prompt

        if kind == "confirm":
            self.bus.emit(confirm_request(turn_id, prompt.id, text, risk, expires_s))
        elif kind == "select":
            self.bus.emit(candidates_event(turn_id, prompt.id, opts, text, expires_s))
        else:
            self.bus.emit(
                Event(
                    type=EventType.ASK_USER,
                    turn_id=turn_id,
                    data={
                        "prompt_id": prompt.id,
                        "question": text,
                        "timeout": expires_s,
                    },
                )
            )

        self.state.set(State.AWAITING_REPLY, turn_id, reason=kind)

        # Pause the handler timeout clock while waiting on the human.
        loop = asyncio.get_running_loop()
        left: float | None = None
        if timeout_cm is not None:
            when = timeout_cm.when()
            if when is not None:
                left = max(0.0, when - loop.time())
                timeout_cm.reschedule(None)

        voice_task: asyncio.Task[None] | None = None
        if self._listen_reply is not None:
            voice_task = asyncio.create_task(self._voice_loop(prompt))

        outcome = "resolved"
        try:
            reply = await asyncio.wait_for(prompt.future, expires_s)
            if reply is None:
                outcome = "cancelled"
            elif kind == "confirm":
                outcome = "confirmed" if reply else "denied"
            return reply
        except TimeoutError:
            outcome = "timeout"
            return None
        except PromptAborted:
            outcome = "cancelled"
            raise
        except asyncio.CancelledError:
            outcome = "cancelled"
            raise PromptAborted("turn cancelled") from None
        finally:
            if voice_task is not None:
                voice_task.cancel()
                with contextlib.suppress(BaseException):
                    await voice_task
            if self._active is prompt:
                self._active = None
            self.bus.emit(prompt_closed(turn_id, prompt.id, outcome))
            if self.state.get() == State.AWAITING_REPLY.value:
                self.state.set(State.THINKING, turn_id, reason="prompt_closed")
            if timeout_cm is not None and left is not None:
                timeout_cm.reschedule(loop.time() + left)

    async def _voice_loop(self, prompt: PendingPrompt) -> None:
        """Listen for a spoken reply; re-listen once if unrecognized, then cancel."""
        assert self._listen_reply is not None
        loop = asyncio.get_running_loop()
        deadline = loop.time() + max(1.0, prompt.expires_s)
        for attempt in range(2):
            if prompt.future.done():
                return
            remaining = deadline - loop.time()
            if remaining <= 0.5:
                return
            if attempt == 0:
                attempt_budget = min(remaining, max(3.0, prompt.expires_s * 0.6))
            else:
                attempt_budget = max(1.0, remaining - 0.5)
            try:
                try:
                    spoken = await self._listen_reply(
                        prompt.turn_id,
                        timeout_s=attempt_budget,  # type: ignore[call-arg]
                    )
                except TypeError:
                    spoken = await self._listen_reply(prompt.turn_id)
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001
                return
            if prompt.future.done():
                return
            if not spoken:
                return
            if self.on_transcript(spoken):
                return
            if attempt == 0 and not prompt.future.done():
                self.bus.emit(
                    Event(
                        type=EventType.PARTIAL,
                        turn_id=prompt.turn_id,
                        data={
                            "text": "Didn't catch that — try again.",
                            "source": "local",
                        },
                    )
                )
        # Still unrecognized after one retry -> cancel (never counts as yes).
        if not prompt.future.done():
            prompt.future.set_result(None)

    def on_transcript(self, text: str) -> bool:
        """Interpret a spoken or typed reply for the active prompt.

        Returns False if unrecognized (caller may re-listen once, then cancel).
        """
        prompt = self._active
        if prompt is None or prompt.future.done():
            return False

        cleaned = _clean_phrase(text)
        if not cleaned:
            return False

        if prompt.kind == "ask":
            prompt.future.set_result(text.strip())
            return True

        if prompt.kind == "confirm":
            yes_words = set(self._vocab.get("confirm", {}).get("yes", ()))
            no_words = set(self._vocab.get("confirm", {}).get("no", ()))
            if cleaned in yes_words:
                prompt.future.set_result(True)
                return True
            if cleaned in no_words:
                prompt.future.set_result(False)
                return True
            return False

        if prompt.kind == "select":
            sel = self._vocab.get("select", {})
            cancel_words = set(sel.get("cancel", ()))
            if cleaned in cancel_words:
                prompt.future.set_result(None)
                return True
            yes_single = set(sel.get("yes_single", ()))
            if len(prompt.options) == 1 and cleaned in yes_single:
                prompt.future.set_result(prompt.options[0])
                return True
            last_words = set(sel.get("last", ()))
            if cleaned in last_words and prompt.options:
                prompt.future.set_result(prompt.options[-1])
                return True

            idx = self._parse_select_index(cleaned, sel.get("ordinals", {}))
            if idx is not None:
                opt = self._option_by_number(prompt.options, idx)
                if opt is not None:
                    prompt.future.set_result(opt)
                    return True
            matched = self._match_option_label(prompt.options, cleaned)
            if matched is not None:
                prompt.future.set_result(matched)
                return True
            return False

        return False

    @staticmethod
    def _strip_select_wrappers(cleaned: str) -> str:
        s = cleaned
        while True:
            nxt = _SELECT_LEAD_RE.sub("", s).strip()
            nxt = _SELECT_TAIL_RE.sub("", nxt).strip()
            if nxt == s:
                return s
            s = nxt

    @classmethod
    def _parse_select_index(cls, cleaned: str, ordinals: dict[str, int]) -> int | None:
        m = _SELECT_NUM_RE.match(cleaned)
        if m:
            return int(m.group(1))
        stripped = cls._strip_select_wrappers(cleaned)
        m2 = _SELECT_NUM_RE.match(stripped)
        if m2:
            return int(m2.group(1))
        if stripped in ordinals:
            return int(ordinals[stripped])
        return None

    @classmethod
    def _match_option_label(
        cls, options: list[dict[str, Any]], cleaned: str
    ) -> dict[str, Any] | None:
        """Match an unambiguous spoken candidate label when no index was given."""
        query = cls._strip_select_wrappers(cleaned)
        if len(query) < 3:
            return None
        exact: list[dict[str, Any]] = []
        partial: list[dict[str, Any]] = []
        q_tokens = set(query.split())
        for opt in options:
            label = _clean_phrase(str(opt.get("label", "")))
            if not label:
                continue
            if label == query or label == cleaned:
                exact.append(opt)
            elif query in label or (q_tokens and q_tokens.issubset(set(label.split()))):
                partial.append(opt)
        if len(exact) == 1:
            return exact[0]
        if not exact and len(partial) == 1:
            return partial[0]
        return None

    @staticmethod
    def _option_by_number(
        options: list[dict[str, Any]], n: int
    ) -> dict[str, Any] | None:
        for opt in options:
            if opt.get("n") == n:
                return opt
        if 1 <= n <= len(options):
            return options[n - 1]
        return None

    def resolve(self, prompt_id: str | None, value: Any) -> bool:
        """Resolve the active prompt from a structured client command (confirm/deny/select)."""
        prompt = self._active
        if prompt is None or prompt.future.done():
            return False
        if prompt_id is not None and prompt.id != prompt_id:
            return False  # stale prompt id -> ignore

        if prompt.kind == "confirm":
            if isinstance(value, bool):
                prompt.future.set_result(value)
                return True
            return False

        if prompt.kind == "select":
            if value is None:
                prompt.future.set_result(None)
                return True
            if isinstance(value, int):
                opt = self._option_by_number(prompt.options, value)
                if opt is not None:
                    prompt.future.set_result(opt)
                    return True
                return False
            if isinstance(value, dict):
                if "id" in value and value["id"] is not None:
                    for opt in prompt.options:
                        if opt.get("id") == value["id"]:
                            prompt.future.set_result(opt)
                            return True
                    return False
                if "n" in value and value["n"] is not None:
                    opt = self._option_by_number(prompt.options, int(value["n"]))
                    if opt is not None:
                        prompt.future.set_result(opt)
                        return True
                    return False
            return False

        if prompt.kind == "ask":
            prompt.future.set_result(str(value) if value is not None else None)
            return True

        return False

    def cancel_turn(self, turn_id: str | None = None) -> None:
        """Abort the active prompt (matching `turn_id` if given) with `PromptAborted`."""
        prompt = self._active
        if prompt is None or prompt.future.done():
            return
        if turn_id is not None and prompt.turn_id != turn_id:
            return
        prompt.future.set_exception(PromptAborted("turn cancelled"))
