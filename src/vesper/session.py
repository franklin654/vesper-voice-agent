"""Listening `Session` controller: wake/PTT triggers, cue/drain, STT, command session, and follow-up replies.

Layer:
    Daemon / Audio Session. Bridges `wake_consumer` / push-to-talk /
    `COMMAND_SESSION` triggers to `Stt.transcribe()` and hands final
    transcripts to `Supervisor.start_text_turn()`.

Boundaries:
    - Owns audio-listening lifecycle only; never routes intents or runs tools.

Feature flags:
    - `features.command_session` enables `start_command_session()` (idle
      timeout `session.command_idle_s`, safety cap `session.command_max_s`).
    - `features.conversation` enables the post-answer follow-up window
      (`session.conversation_idle_s`, off by default).

Concurrency:
    - Async tasks on the daemon's single `asyncio` event loop.

Invariants:
    - Always plays `Cue` to completion and calls `drain()` on the wake queue
      before subscribing `"stt"`, and drains again before returning to `IDLE`,
      so neither the wake phrase nor the chime is ever transcribed.
    - Push-to-talk passes `mic.preroll()` (~1 s) to preserve the first
      syllable and waits up to `ptt_grace_s` (`1.5` s) after key release.
    - `COMMAND_SESSION` exits on `COMMAND_EXIT_PHRASES`, idle silence,
      `end_command_session()`, cancellation, or `session.command_max_s`
      (10 min safety cap).

Failure modes:
    - STT or listening exceptions are logged, emit recoverable `ERROR`
      events, clean up `"stt"` subscription, drain wake audio, and restore
      `State.IDLE` in `finally`.

Side effects:
    - Plays wake/tick cues, subscribes/unsubscribes `FrameHub`, emits
      `WAKE`/`PARTIAL`/`FINAL`/`ERROR`, logs `wake.jsonl` via `WakeLogger`,
      and dumps `trace.jsonl` when a turn ends before hand-off.

References:
    - Design v2.0.6 (Audio pipeline & Session), Phase 2 Guide v2.0.6 (§11).
"""

import asyncio
import contextlib
import logging
from datetime import datetime
from typing import Any

from .audio.wake import drain
from .logging import new_turn_id
from .protocol import Event, EventType, State, error
from .router.normalize import normalize
from .stt.base import SttResult
from .trace import Trace

log = logging.getLogger(__name__)

COMMAND_EXIT_PHRASES = frozenset(
    {
        "that's all",
        "thats all",
        "stop listening",
        "exit command mode",
        "end command mode",
        "leave command mode",
    }
)


class Session:
    """One listening session: trigger, cue, drain, STT, hand the text to the supervisor."""

    def __init__(
        self,
        cfg,
        bus,
        state,
        hub,
        mic,
        stt,
        supervisor,
        cue,
        ptt_grace_s: float = 1.5,
        wake_logger: Any = None,
        wake_stats: Any = None,
        tick_cue: Any = None,
    ):
        """Initialise the listening session controller (`ptt_grace_s` in seconds)."""
        self.cfg, self.bus, self.state, self.hub = cfg, bus, state, hub
        self.mic, self.stt, self.sup, self.cue = mic, stt, supervisor, cue
        self.tick_cue = tick_cue
        self.ptt_grace_s = ptt_grace_s
        self.wake_logger = wake_logger
        self.wake_stats = wake_stats
        self._task: asyncio.Task | None = None
        self._ptt_open: asyncio.Event | None = None
        self._rest_state: State = State.IDLE
        self._cmd_task: asyncio.Task | None = None
        self._cmd_stop = asyncio.Event()
        self._conv_task: asyncio.Task | None = None

    @property
    def busy(self) -> bool:
        """Return `True` if a single-shot listening or command-session task is active."""
        return (self._task is not None and not self._task.done()) or (
            self._cmd_task is not None and not self._cmd_task.done()
        )

    @property
    def in_command_session(self) -> bool:
        """Return `True` while the session's rest state is `State.COMMAND_SESSION`."""
        return self._rest_state is State.COMMAND_SESSION

    def rest_state(self) -> State:
        """Return the state `Supervisor` should restore after a turn completes."""
        return self._rest_state

    # --- triggers -------------------------------------------------------
    def on_wake(self, score: float, audio: Any = None) -> None:
        """Handle a wake-word detection from `wake_consumer` and begin listening."""
        self._begin(
            "wake", {"score": round(score, 3)}, wake_score=score, wake_audio=audio
        )

    def on_ptt(self, action: str) -> None:
        """Handle push-to-talk `"start"`, `"stop"`, or `"toggle"` commands."""
        listening = (
            self._ptt_open is not None
            and not self._ptt_open.is_set()
            and self.state.get() == State.LISTENING.value
        )
        if action == "toggle":
            action = "stop" if listening else "start"
        if action == "start":
            if self.state.get() != State.IDLE.value or self.busy:
                return
            self._ptt_open = asyncio.Event()
            self._begin("ptt", {})
        elif action == "stop" and self._ptt_open is not None:
            self._ptt_open.set()  # releasing the key ends the utterance

    def cancel(self) -> None:
        """Cancel any active listening task, command session, or conversation window."""
        if self._task is not None and not self._task.done():
            self._task.cancel()
        self.end_command_session()
        if self._conv_task is not None and not self._conv_task.done():
            self._conv_task.cancel()

    # --- command session & flagged conversation mode (Step 11) ----------
    def start_command_session(self, reason: str = "command_session") -> bool:
        """Enter wake-word-free `COMMAND_SESSION` mode if `features.command_session` is enabled."""
        if not self.cfg.features.command_session:
            return False
        if self._cmd_task is not None and not self._cmd_task.done():
            return True
        if self._conv_task is not None and not self._conv_task.done():
            self._conv_task.cancel()
        self._rest_state = State.COMMAND_SESSION
        self._cmd_stop.clear()
        if self.state.get() == State.IDLE.value:
            self.state.set(State.COMMAND_SESSION, reason=reason)
        self._cmd_task = asyncio.create_task(self._command_session_loop())
        return True

    def end_command_session(self) -> None:
        """Exit `COMMAND_SESSION` mode cleanly and return to `State.IDLE` if no turn is active."""
        was_active = self._rest_state is State.COMMAND_SESSION
        self._rest_state = State.IDLE
        self._cmd_stop.set()
        if self._cmd_task is not None and not self._cmd_task.done():
            self._cmd_task.cancel()
        if was_active and not self.sup.busy:
            self.state.force_idle()

    async def _command_session_loop(self) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.cfg.session.command_max_s
        q = None
        try:
            # If started via a voice/typed "command mode" intent, let that turn finish first.
            await self.sup.wait_current_turn()
            if self._cmd_stop.is_set() or self._rest_state is not State.COMMAND_SESSION:
                return
            self.state.set(State.COMMAND_SESSION, reason="command_session")
            if self.tick_cue is not None:
                await self.tick_cue.play()
            self._drain_wake()

            while (
                not self._cmd_stop.is_set()
                and self._rest_state is State.COMMAND_SESSION
            ):
                rem_cap = deadline - loop.time()
                if rem_cap <= 0:
                    break
                wait_s = min(self.cfg.session.command_idle_s, rem_cap)
                turn_id = new_turn_id()
                trace = Trace(turn_id, source="command_session")
                self._drain_wake()
                q = self.hub.subscribe("stt")
                try:
                    self.state.set(State.LISTENING, turn_id, reason="command_session")
                    stt_task = asyncio.create_task(
                        self._transcribe(
                            q,
                            None,
                            turn_id,
                            "command_session",
                            no_speech_s=wait_s,
                            trace=trace,
                        )
                    )
                    stop_task = asyncio.create_task(self._cmd_stop.wait())
                    done, pending = await asyncio.wait(
                        {stt_task, stop_task},
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    for p in pending:
                        p.cancel()
                        with contextlib.suppress(BaseException):
                            await p
                    if stop_task in done or self._cmd_stop.is_set():
                        break
                    result = stt_task.result()
                finally:
                    self.hub.unsubscribe("stt")
                    q = None
                    self._drain_wake()

                if (
                    self._cmd_stop.is_set()
                    or self._rest_state is not State.COMMAND_SESSION
                ):
                    break
                if not result.text:
                    # Idle silence -> exit command session cleanly
                    break

                self.bus.emit(
                    Event(
                        type=EventType.FINAL,
                        turn_id=turn_id,
                        data={"text": result.text, "source": result.source},
                    )
                )
                if normalize(result.text) in COMMAND_EXIT_PHRASES:
                    self.bus.emit(
                        Event(
                            type=EventType.ANSWER,
                            turn_id=turn_id,
                            data={"text": "Ending command mode."},
                        )
                    )
                    break

                self.sup.start_text_turn(
                    result.text,
                    turn_id=turn_id,
                    trace=trace,
                    source="command_session",
                )
                await self.sup.wait_current_turn()

                if (
                    self._cmd_stop.is_set()
                    or self._rest_state is not State.COMMAND_SESSION
                ):
                    break
                if self.tick_cue is not None:
                    await self.tick_cue.play()
                self._drain_wake()
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("command session failed; returning to IDLE")
            self.bus.emit(error(None, "command_session_failed", recoverable=True))
        finally:
            if q is not None:
                self.hub.unsubscribe("stt")
            self._rest_state = State.IDLE
            self._cmd_stop.set()
            self._drain_wake()
            if not self.sup.busy:
                self.state.force_idle()

    def on_turn_done(self, _turn_id: str, got_answer: bool) -> None:
        """Flagged conversation mode (off by default): brief follow-up window after an answer."""
        if (
            not self.cfg.features.conversation
            or not got_answer
            or self._rest_state is not State.IDLE
            or self.busy
        ):
            return
        self._rest_state = State.CONVERSATION
        self._conv_task = asyncio.create_task(self._conversation_window())

    async def _conversation_window(self) -> None:
        q = None
        try:
            self.state.set(State.CONVERSATION, reason="conversation")
            self._drain_wake()
            turn_id = new_turn_id()
            trace = Trace(turn_id, source="conversation")
            q = self.hub.subscribe("stt")
            try:
                self.state.set(State.LISTENING, turn_id, reason="conversation")
                result = await self._transcribe(
                    q,
                    None,
                    turn_id,
                    "conversation",
                    no_speech_s=self.cfg.session.conversation_idle_s,
                    trace=trace,
                )
            finally:
                self.hub.unsubscribe("stt")
                q = None
                self._drain_wake()

            self._rest_state = State.IDLE
            if not result.text or normalize(result.text) in COMMAND_EXIT_PHRASES:
                self.state.force_idle(turn_id)
                return
            self.bus.emit(
                Event(
                    type=EventType.FINAL,
                    turn_id=turn_id,
                    data={"text": result.text, "source": result.source},
                )
            )
            self.sup.start_text_turn(
                result.text, turn_id=turn_id, trace=trace, source="conversation"
            )
        except asyncio.CancelledError:
            self._rest_state = State.IDLE
            if not self.sup.busy:
                self.state.force_idle()
            raise
        except Exception:
            log.exception("conversation window failed")
            self._rest_state = State.IDLE
            if not self.sup.busy:
                self.state.force_idle()
        finally:
            if q is not None:
                self.hub.unsubscribe("stt")

    def _drain_wake(self) -> None:
        wake_q = self.hub.get("wake")
        if wake_q is not None:
            drain(wake_q)

    def _begin(
        self,
        source: str,
        data: dict,
        *,
        wake_score: float | None = None,
        wake_audio: Any = None,
    ) -> None:
        if self.state.get() != State.IDLE.value or self.busy:
            return  # a turn or session is already running
        turn_id = new_turn_id()
        trace = Trace(turn_id, source=source)
        trace.mark("wake")
        self.state.set(State.LISTENING, turn_id, reason=source)
        self.bus.emit(
            Event(
                type=EventType.WAKE,
                turn_id=turn_id,
                data={
                    "source": source,
                    "threshold": self.cfg.wakeword.threshold,
                    **data,
                },
            )
        )
        self._task = asyncio.create_task(
            self._listen(
                turn_id,
                source,
                trace=trace,
                wake_score=wake_score,
                wake_audio=wake_audio,
            )
        )

    # --- the sequence ---------------------------------------------------
    async def _listen(
        self,
        turn_id: str,
        source: str,
        *,
        trace: Trace | None = None,
        wake_score: float | None = None,
        wake_audio: Any = None,
    ) -> None:
        q = None
        outcome = "empty"
        trace_outcome = "error"
        handed_off = False
        try:
            preroll = None
            if source == "wake":
                prep = getattr(self.stt, "prepare_early", None)
                if callable(prep):
                    await asyncio.gather(
                        self.cue.play(), prep(trace=trace), return_exceptions=True
                    )
                else:
                    await (
                        self.cue.play()
                    )  # chime ends first, so cue is never transcribed
                if trace is not None:
                    trace.mark("cue_end")
                wake_q = self.hub.get("wake")
                if wake_q is not None:
                    drain(wake_q)  # and the wake phrase itself is never sent
            elif self.mic is not None:
                preroll = self.mic.preroll()  # push-to-talk keeps the first syllable
            q = self.hub.subscribe("stt")
            result = await self._transcribe(q, preroll, turn_id, source, trace=trace)
            if result.text:
                outcome = "transcript"
                if trace is not None:
                    trace.mark("final_transcript")
                self.bus.emit(
                    Event(
                        type=EventType.FINAL,
                        turn_id=turn_id,
                        data={"text": result.text, "source": result.source},
                    )
                )
                # Supervisor moves LISTENING -> THINKING and owns return to IDLE.
                handed_off = bool(
                    self.sup.start_text_turn(result.text, turn_id=turn_id, trace=trace)
                )
            else:
                outcome = "timeout" if result.reason == "no_speech" else "empty"
                trace_outcome = "no_speech" if result.reason == "no_speech" else "error"
                self.bus.emit(
                    error(turn_id, result.reason, "no usable speech", recoverable=True)
                )
        except asyncio.CancelledError:
            trace_outcome = "cancelled"
            self.bus.emit(error(turn_id, "cancelled", recoverable=True))
            raise
        except Exception:
            trace_outcome = "error"
            log.exception("session failed")
            self.bus.emit(error(turn_id, "internal", recoverable=True))
        finally:
            if trace is not None and not handed_off:
                trace.meta["outcome"] = trace_outcome
                trace.mark("turn_end")
                trace.dump(str(self.cfg.state_dir / "trace.jsonl"))
            if source == "wake" and self.wake_logger is not None:
                record = {
                    "ts": datetime.now().astimezone().isoformat(timespec="seconds"),
                    "turn_id": turn_id,
                    "score": round(float(wake_score or 0.0), 3),
                    "threshold": self.cfg.wakeword.threshold,
                    "stride": (
                        self.wake_stats.stride if self.wake_stats is not None else 1
                    ),
                    "avg_ms": (
                        round(self.wake_stats.avg_ms, 1)
                        if self.wake_stats is not None
                        else 0.0
                    ),
                    "outcome": outcome,
                }
                clip = wake_audio if self.cfg.wakeword.save_clips else None
                self.wake_logger.submit(record, clip)
            if q is not None:
                self.hub.unsubscribe("stt")
            wake_q = self.hub.get("wake")
            if wake_q is not None:
                drain(wake_q)  # drain again before IDLE
            self._ptt_open = None
            if not self.sup.busy:  # a turn only exists when we had text
                self.state.force_idle(turn_id)

    async def _transcribe(
        self,
        q,
        preroll,
        turn_id: str,
        source: str,
        *,
        no_speech_s: float | None = None,
        trace: Trace | None = None,
    ):
        def on_partial(text: str, *, source: str = "cloud") -> None:
            self.bus.emit(
                Event(
                    type=EventType.PARTIAL,
                    turn_id=turn_id,
                    data={"text": text, "source": source},
                )
            )

        async def _call_stt():
            kwargs: dict[str, Any] = {}
            if trace is not None:
                kwargs["trace"] = trace
            if no_speech_s is not None:
                kwargs["no_speech_s"] = no_speech_s
            try:
                return await self.stt.transcribe(q, on_partial, preroll, **kwargs)
            except TypeError:
                return await self.stt.transcribe(q, on_partial, preroll)

        task = asyncio.create_task(_call_stt())
        if source == "ptt" and self._ptt_open is not None:
            waiter = asyncio.create_task(self._ptt_open.wait())
            done, _ = await asyncio.wait(
                {task, waiter}, return_when=asyncio.FIRST_COMPLETED
            )
            if waiter in done and not task.done():
                try:
                    return await asyncio.wait_for(
                        asyncio.shield(task), timeout=self.ptt_grace_s
                    )
                except TimeoutError:
                    task.cancel()
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass
                    return SttResult(None, "no_speech")
            waiter.cancel()
        return await task

    async def listen_for_reply(
        self, turn_id: str, *, timeout_s: float | None = None
    ) -> str | None:
        """Listen directly for a spoken follow-up to ask_user/prompts (no wake word needed)."""
        wake_q = self.hub.get("wake")
        if wake_q is not None:
            drain(wake_q)
        q = self.hub.subscribe("stt")
        budget = (
            min(float(timeout_s), float(self.cfg.timeouts.follow_up_s))
            if timeout_s is not None
            else self.cfg.timeouts.follow_up_s
        )
        try:

            def on_partial(text: str, *, source: str = "cloud") -> None:
                self.bus.emit(
                    Event(
                        type=EventType.PARTIAL,
                        turn_id=turn_id,
                        data={"text": text, "source": source},
                    )
                )

            try:
                result = await self.stt.transcribe(
                    q, on_partial, None, no_speech_s=budget
                )
            except TypeError:
                result = await self.stt.transcribe(q, on_partial, None)
            if result.text:
                self.bus.emit(
                    Event(
                        type=EventType.FINAL,
                        turn_id=turn_id,
                        data={"text": result.text, "source": result.source},
                    )
                )
                return result.text
            return None
        finally:
            self.hub.unsubscribe("stt")
            wake_q = self.hub.get("wake")
            if wake_q is not None:
                drain(wake_q)
