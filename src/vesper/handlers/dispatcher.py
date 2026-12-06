"""Single tool-call execution gate (`Dispatcher`) shared by router and agent.

Layer:
    Handlers / Dispatcher. Enforces profile membership, `background` profile
    read-only+safe restrictions, `privileged` refusal, Pydantic argument
    validation, optional speaker verification on destructive calls, risk and
    untrusted-output confirmation policy, per-handler timeouts, undo logging,
    and audit logging.

Boundaries:
    - Every tool invocation from both the deterministic router and the LLM
      agent MUST go through `Dispatcher.call()`; nothing may call
      `Handler.run` directly.
    - Does not know whether the caller is the router or `LangChainBackend`.

Feature flags:
    - Speaker verification on `risk == "destructive"` runs only when
      `speaker_verify_enabled` (`features.speaker_verify`) is `True` and a
      `verify_speaker` callable is supplied (ADR 0005).

Concurrency:
    - Async-only on the daemon's single `asyncio` event loop. Wraps each
      handler call in `asyncio.timeout(h.timeout_s)` and binds the timeout
      context manager to `HandlerContext` so human prompts pause the clock.

Invariants:
    - `read_only` != `safe`: `background` profile runs only handlers with
      `h.read_only and h.risk == "safe"`.
    - `risk == "privileged"` is always refused by voice.
    - Confirmation is required when `h.risk == "destructive"` OR when
      `turn.saw_untrusted and h.risk != "safe"`.
    - Handlers with `untrusted_output=True` set `turn.saw_untrusted = True`
      for the rest of the turn.
    - Reversible successes with `result.inverse` push to `UndoLog` and emit
      `EventType.ACTION_DONE` (unless `record_undo=False`, as during undo).

Failure modes:
    - `TimeoutError`, `PromptAborted`, and any `Exception` inside `h.run` are
      caught and converted into `Result.error_(...)` — a handler can never
      kill the daemon.
    - SQLite errors in `UndoLog.push` or `AuditLog.write` are logged and emit
      `EventType.HEALTH(component="db", status="degraded")` rather than
      failing the user's completed action.

Side effects:
    - Executes the target handler, writes to `audit` and `undo_log` tables in
      `vesper.db`, and emits `ACTION_DONE` / `HEALTH` events on `EventBus`.

References:
    - Design v2.0.6 (Single tool-call path & Risk classes), Phase 2 Guide
      v2.0.6 (§1, §12.2), ADR 0005.
"""

import asyncio
import inspect
import logging
from collections.abc import Awaitable, Callable
from datetime import datetime
from typing import Any

from pydantic import ValidationError

from ..bus import EventBus
from ..prompts import PromptAborted, Prompts
from ..protocol import Event, EventType, action_done
from .audit import AuditLog
from .ctx import HandlerContext, Turn
from .registry import Handler, Registry
from .result import Result
from .undo import UndoLog

log = logging.getLogger(__name__)


class Dispatcher:
    """Single door for executing every handler (from both router and agent)."""

    def __init__(
        self,
        registry: Registry,
        prompts: Prompts,
        bus: EventBus,
        audit: AuditLog,
        undo: UndoLog,
        *,
        clock: Callable[[], datetime] | None = None,
        confirm_s: float = 15.0,
        select_s: float = 15.0,
        ask_s: float = 15.0,
        verify_speaker: Callable[[Turn], Awaitable[bool]] | None = None,
        speaker_verify_enabled: bool = False,
    ):
        """Initialise the dispatcher with policy dependencies and prompt timeouts (seconds)."""
        self.registry = registry
        self.prompts = prompts
        self.bus = bus
        self.audit = audit
        self.undo = undo
        self.clock = clock
        self.confirm_s = confirm_s
        self.select_s = select_s
        self.ask_s = ask_s
        self.verify_speaker = verify_speaker
        self.speaker_verify_enabled = speaker_verify_enabled

    async def call(
        self,
        tool_id: str,
        args: dict[str, Any],
        turn: Turn,
        *,
        record_undo: bool = True,
    ) -> Result:
        """Execute `tool_id` through all safety, validation, timeout, undo, and audit gates.

        Args:
            tool_id: Canonical handler ID in `Registry`.
            args: Raw argument dict (validated against `args_model` if set).
            turn: Active `Turn` context.
            record_undo: Whether to push `Result.inverse` to `UndoLog` and
                emit `ACTION_DONE` (set `False` when replaying an undo).

        Returns:
            Handler `Result` (never raises for handler errors, timeouts, or
            policy refusals).
        """
        h = self.registry.get(tool_id)
        if h is None:
            return Result.error_("I don't have that tool")
        if turn.profile not in h.profiles:
            return await self._refuse(turn, h, args, "not available in this profile")
        if turn.profile == "background" and not (h.read_only and h.risk == "safe"):
            return await self._refuse(
                turn, h, args, "background runs may only use read-only safe tools"
            )
        if h.risk == "privileged":
            return await self._refuse(turn, h, args, "not available by voice")

        validated_args = args
        if h.args_model is not None:
            try:
                validated_args = h.args_model(**args).model_dump()
            except ValidationError as exc:
                res = Result.error_(f"Invalid arguments: {exc.errors()[0]['msg']}")
                await self._write_audit(turn, h, args, res, refused="invalid_args")
                return res

        if (
            self.speaker_verify_enabled
            and h.risk == "destructive"
            and self.verify_speaker is not None
        ):
            verified = await self.verify_speaker(turn)
            if not verified:
                return await self._refuse(
                    turn, h, validated_args, "speaker not verified"
                )

        ctx = HandlerContext(
            turn=turn,
            prompts=self.prompts,
            bus=self.bus,
            clock=self.clock,
            handler=h,
            confirm_s=self.confirm_s,
            select_s=self.select_s,
            ask_s=self.ask_s,
        )
        needs_confirm = h.risk == "destructive" or (
            turn.saw_untrusted and h.risk != "safe"
        )
        if turn.trace is not None:
            turn.trace.mark("tool_start")
        try:
            async with asyncio.timeout(h.timeout_s) as cm:
                ctx.bind_timeout(cm)
                if needs_confirm:
                    text = (
                        h.describe(validated_args)
                        if h.describe
                        else f"{h.id} {validated_args}"
                    )
                    if inspect.isawaitable(text):
                        text = await text
                    if not await ctx.confirm(text, risk=h.risk):
                        return await self._refuse(
                            turn, h, validated_args, "not confirmed"
                        )
                result = await h.run(ctx, **validated_args)
        except TimeoutError:
            result = Result.error_("that took too long")
        except PromptAborted:
            result = Result.error_("cancelled")
        except Exception:
            log.exception("handler failed", extra={"data": {"tool": h.id}})
            result = Result.error_("that didn't work")
        finally:
            if turn.trace is not None:
                turn.trace.mark("tool_end")

        if h.untrusted_output:
            turn.saw_untrusted = True

        if record_undo and result.ok and result.inverse is not None:
            try:
                undo_id = await self.undo.push(turn, h.id, result.inverse)
                self.bus.emit(action_done(turn.id, result.summary, undo_id))
            except Exception:
                log.exception("undo push failed", extra={"data": {"tool": h.id}})
                self.bus.emit(
                    Event(
                        type=EventType.HEALTH,
                        data={"component": "db", "status": "degraded"},
                    )
                )
                suffix = "done, but it can't be undone"
                result.summary = (
                    f"{result.summary} ({suffix})" if result.summary else suffix
                )

        if result.ok and result.summary:
            turn.last_summary = result.summary

        await self._write_audit(turn, h, validated_args, result)
        return result

    async def _refuse(
        self, turn: Turn, h: Handler, args: dict[str, Any], reason: str
    ) -> Result:
        res = Result.error_(reason)
        await self._write_audit(turn, h, args, res, refused=reason)
        return res

    async def _write_audit(
        self,
        turn: Turn,
        h: Handler,
        args: dict[str, Any],
        result: Result,
        *,
        refused: str | None = None,
    ) -> None:
        try:
            await self.audit.write(turn, h, args, result, refused=refused)
        except Exception:
            log.exception("audit write failed", extra={"data": {"tool": h.id}})
            self.bus.emit(
                Event(
                    type=EventType.HEALTH,
                    data={"component": "db", "status": "degraded"},
                )
            )
