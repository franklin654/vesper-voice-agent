"""Vesper daemon (`vesperd`) entrypoint and single-loop service orchestrator.

Layer:
    Daemon / Entrypoint (`python -m vesper.daemon`). Boots configuration,
    structured JSON logging, SQLite (`Db` + `AsyncSqliteSaver`), entity
    indexes (`EntityStore` + `IndexRefresher`), desktop backends, handler
    `Registry` + `Dispatcher`, Tier-1/2 routers + `LangChainBackend` behind
    `CompositeBackend`, `MicSupervisor`, `wake_consumer`, `Session`,
    `Supervisor`, `JobRunner`, and the loopback FastAPI/WebSocket server.

Boundaries:
    - Wiring and lifecycle management only; business logic belongs in the
      subsystem modules.
    - Refuses to bind the local API to any non-loopback host (enforced in
      `vesper.api.ensure_loopback`).

Feature flags:
    - Wires capabilities conditionally from `cfg.features`: `router`,
      `semantic_router`, `system_handlers`, `windows`, `files`, `scheduler`,
      `local_stt`, `command_session`, `conversation`, `speaker_verify`.

Concurrency:
    - Single `asyncio` event loop hosting all daemon tasks inside a
      `TaskGroup`; `MicThread` and `WakeLogger` run on daemon OS threads;
      wake-word, Tier-2 embedding, Vosk, and Whisper run on dedicated
      1-thread executors.

Invariants:
    - Runs `recover_pending_threads()` on start-up so threads left parked on
      `ask_user` before a crash/restart are resumed with `None`.
    - Cleans up `.vesper-partial-*` files on start-up when `features.files`
      is enabled.
    - Closes all `aiosqlite` connections, `KWinWindowManager`, STT clients,
      `MicSupervisor`, and `WakeLogger` in `finally` on `SIGINT`/`SIGTERM`.

Failure modes:
    - `MicSupervisor` retries mic failures with backoff (`MIC_MAX_RETRIES`,
      `MIC_RETRY_DELAY_S`) and degrades cleanly via `HEALTH` / `ERROR` events.
    - Missing `llama-server` or missing Sarvam key degrades health rather
      than crashing `vesperd`.

Side effects:
    - Writes `0600` session token, opens `vesper.db` and `checkpoints.db`,
      listens on `127.0.0.1:8765`, captures mic audio, and serves D-Bus /
      notifications.

References:
    - Design v2.0.6 (Daemon), Implementation Plan v2.0.6, Phase 2 Guide
      v2.0.6 (§1–§12).
"""

import asyncio
import contextlib
import logging
import signal
from typing import Any

import aiosqlite
import httpx
import uvicorn
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from ..agent.adapters import tools_for_profile
from ..agent.langchain_backend import LangChainBackend
from ..api import build_app, ensure_loopback, make_token
from ..audio.cue import Cue, generate_cue_wav, generate_tick_wav
from ..audio.hub import FrameHub
from ..audio.mic import MicThread
from ..audio.wake import WakeStats, drain, load_model, wake_consumer
from ..audio.wakelog import WakeLogger
from ..backends.select import select_backend
from ..bus import EventBus
from ..config import Config, load_config
from ..db import Db
from ..files.workingset import WorkingSet
from ..handlers.audit import AuditLog
from ..handlers.dispatcher import Dispatcher
from ..handlers.files import (
    cleanup_partial_files,
    register_file_handlers,
    register_undo_handler,
)
from ..handlers.placeholders import register_placeholders
from ..handlers.registry import Registry
from ..handlers.reminders import register_reminder_handlers
from ..handlers.session import register_session_handlers
from ..handlers.system import (
    register_calc_handlers,
    register_system_handlers,
    register_time_handlers,
)
from ..handlers.undo import UndoLog
from ..handlers.windows import (
    register_window_handlers,
    register_window_slot_resolver,
)
from ..index.refresher import IndexRefresher
from ..index.store import EntityStore
from ..logging import setup_logging
from ..prompts import Prompts
from ..protocol import Event, EventType, error
from ..router.composite import CompositeBackend
from ..router.intents import (
    COMMAND_SESSION_INTENT_FILES,
    FILE_INTENT_FILES,
    SCHEDULER_INTENT_FILES,
    SYSTEM_HANDLER_INTENT_FILES,
    WINDOW_INTENT_FILES,
    load_intents,
)
from ..router.semantic import OnnxEmbedder, SemanticRouter
from ..router.slots import default_slot_registry
from ..router.tier1 import Tier1Router
from ..sched.prefs import Prefs
from ..sched.runner import JobRunner
from ..sched.store import JobStore
from ..sched.timeparse import warm_dateparser_in_background
from ..session import Session
from ..session_ids import SessionIds
from ..state import StateMachine
from ..stt.base import SttResult
from ..stt.sarvam import SarvamStt
from ..supervisor import Supervisor

log = logging.getLogger(__name__)

MODEL_HEALTH_RETRY_S = 15.0
MODEL_HEALTH_POLL_S = 60.0
MIC_RETRY_DELAY_S = 2.0
MIC_MAX_RETRIES = 5


class _NoSignalServer(uvicorn.Server):
    """Uvicorn server that leaves SIGTERM/SIGINT handling to the daemon's event loop."""

    def install_signal_handlers(self) -> None:
        return None


class _UnavailableStt:
    """Fallback when Sarvam credentials are missing; keeps typed turns working."""

    async def transcribe(self, frames, on_partial, preroll=None) -> SttResult:
        return SttResult(None, "stt_unavailable")


class MicSupervisor:
    """Owns the active MicThread and restarts it with backoff if audio capture fails."""

    def __init__(
        self,
        loop: asyncio.AbstractEventLoop,
        hub: FrameHub,
        bus: EventBus,
        device_index: int = -1,
        max_retries: int = MIC_MAX_RETRIES,
        retry_delay_s: float = MIC_RETRY_DELAY_S,
        mic_factory=MicThread,
    ):
        """Initialise the mic supervisor with retry limits and backoff delay (`retry_delay_s`, seconds)."""
        self.loop = loop
        self.hub = hub
        self.bus = bus
        self.device_index = device_index
        self.max_retries = max_retries
        self.retry_delay_s = retry_delay_s
        self._mic_factory = mic_factory
        self._mic: MicThread | None = None
        self._failures = 0
        self._stopped = False
        self._retry_task: asyncio.Task[None] | None = None

    def start(self) -> None:
        """Spawn and start a new `MicThread` unless already stopped."""
        if self._stopped:
            return
        self._mic = self._mic_factory(
            self.loop,
            self.hub.publish,
            on_failure=self._on_failure,
            device_index=self.device_index,
        )
        self._mic.start()

    def _on_failure(self, exc: Exception) -> None:
        if self._stopped:
            return
        self._failures += 1
        if self._failures <= self.max_retries:
            log.warning(
                "mic failed (%r); retrying (%d/%d) in %.1fs",
                exc,
                self._failures,
                self.max_retries,
                self.retry_delay_s,
            )
            self.bus.emit(
                error(
                    None,
                    "mic_failed",
                    "Microphone error; reconnecting.",
                    recoverable=True,
                )
            )
            self._retry_task = asyncio.create_task(self._restart_after_delay())
        else:
            log.error("mic failed %d times; giving up", self._failures)
            self.bus.emit(
                Event(
                    type=EventType.HEALTH,
                    data={"component": "mic", "status": "error"},
                )
            )
            self.bus.emit(
                error(
                    None,
                    "mic_failed",
                    "Microphone unavailable.",
                    recoverable=False,
                )
            )

    async def _restart_after_delay(self) -> None:
        await asyncio.sleep(self.retry_delay_s)
        if not self._stopped:
            self.start()

    def preroll(self) -> list[list[int]]:
        """Return the active `MicThread`'s pre-roll ring snapshot (or `[]` if stopped)."""
        return self._mic.preroll() if self._mic is not None else []

    def stop(self) -> None:
        """Stop retry scheduling and cleanly join the active `MicThread`."""
        self._stopped = True
        if self._retry_task is not None and not self._retry_task.done():
            self._retry_task.cancel()
        if self._mic is not None:
            self._mic.stop_event.set()
            if self._mic.is_alive():
                self._mic.join(timeout=1.0)


async def check_model_health(cfg: Config, bus: EventBus) -> bool:
    """Check whether the local LLM endpoint responds; emit a health event."""
    url = f"{cfg.llm.base_url.rstrip('/')}/models"
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(url)
            resp.raise_for_status()
    except Exception as exc:  # noqa: BLE001
        log.warning("model health check failed: %r", exc)
        bus.emit(
            Event(
                type=EventType.HEALTH,
                data={"component": "llm", "status": "degraded"},
            )
        )
        bus.emit(
            error(
                None,
                "model_unavailable",
                "The local model is not responding.",
                recoverable=True,
            )
        )
        return False
    bus.emit(Event(type=EventType.HEALTH, data={"component": "llm", "status": "ok"}))
    return True


async def _model_health_loop(
    cfg: Config, bus: EventBus, shutdown: asyncio.Event
) -> None:
    while not shutdown.is_set():
        ok = await check_model_health(cfg, bus)
        delay = MODEL_HEALTH_POLL_S if ok else MODEL_HEALTH_RETRY_S
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(shutdown.wait(), timeout=delay)


async def _wake_stats_loop(
    stats: WakeStats, shutdown: asyncio.Event, interval_s: float = 60.0
) -> None:
    while not shutdown.is_set():
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(shutdown.wait(), timeout=interval_s)
        if shutdown.is_set():
            break
        log.info(
            "wake stats: avg_ms=%.1f stride=%d scored=%d skipped=%d",
            stats.avg_ms,
            stats.stride,
            stats.scored,
            stats.skipped,
            extra={
                "data": {
                    "avg_ms": round(stats.avg_ms, 1),
                    "stride": stats.stride,
                    "scored": stats.scored,
                    "skipped": stats.skipped,
                }
            },
        )


async def recover_pending_threads(
    backend: Any,
    bus: EventBus,
    max_passes: int = 3,
    sessions: SessionIds | None = None,
) -> list[str]:
    """Resume any threads (sessions) left parked on an unanswered ask_user after a restart."""
    ids = list(await backend.pending_threads())
    for tid in ids:
        bus.emit(
            error(
                tid,
                "recovered_after_restart",
                "Recovered an unanswered question after restart.",
                recoverable=True,
            )
        )
        for _ in range(max_passes):
            if await backend.pending_question(tid) is None:
                break
            async for _ in backend.resume(tid, None):
                pass
    if ids and sessions is not None:
        sessions.new("recovered_after_restart")
    return ids


def _build_stt(
    cfg: Config,
    bus: EventBus,
    *,
    intents: Any = None,
    entity_store: Any = None,
    router: Any = None,
):
    cloud: Any = None
    try:
        cloud = SarvamStt(cfg)
    except Exception as exc:  # noqa: BLE001
        log.warning("Sarvam STT disabled at startup: %r", exc)
        bus.emit(
            Event(
                type=EventType.HEALTH,
                data={"component": "stt", "status": "degraded"},
            )
        )

    if cfg.features.local_stt and intents is not None:
        from pathlib import Path

        from ..stt.hybrid import HybridStt
        from ..stt.local import (
            OfflineOpenRecognizer,
            PhraseGrammarManager,
            VoskCommandRecognizer,
        )
        from ..stt.vad import SileroVad, WebRtcVad

        vosk_dir = Path(cfg.stt.vosk_model).expanduser()
        if vosk_dir.exists():
            try:
                silero_path = Path(cfg.stt.silero_model).expanduser()
                if cfg.stt.vad == "silero" and silero_path.exists():
                    vad: Any = SileroVad(silero_path, hangover_ms=cfg.stt.hangover_ms)
                else:
                    vad = WebRtcVad(hangover_ms=cfg.stt.hangover_ms)
                grammar = PhraseGrammarManager(
                    intents,
                    entity_names=(
                        entity_store.names if entity_store is not None else None
                    ),
                    max_phrases=cfg.stt.max_phrases,
                )
                local_rec = VoskCommandRecognizer(vosk_dir, grammar)
                open_local = OfflineOpenRecognizer(
                    cfg.stt.whisper_model, download_root=cfg.stt.whisper_dir
                )
                if cloud is not None:
                    bus.emit(
                        Event(
                            type=EventType.HEALTH,
                            data={"component": "stt", "status": "ok"},
                        )
                    )
                return HybridStt(
                    cfg,
                    vad=vad,
                    local=local_rec,
                    cloud=cloud,
                    open_local=open_local,
                    bus=bus,
                    tier1_matches=(
                        router.matches_resolved if router is not None else None
                    ),
                    confidence_floor=cfg.stt.confidence_floor,
                    pace_factor=cfg.stt.replay_pace_factor,
                    on_turn_active=grammar.set_in_turn,
                )
            except Exception as exc:  # noqa: BLE001
                log.warning("HybridStt unavailable at startup: %r", exc)

    if cloud is None:
        return _UnavailableStt()
    bus.emit(Event(type=EventType.HEALTH, data={"component": "stt", "status": "ok"}))
    return cloud


async def _close_stt(stt: Any) -> None:
    target = getattr(stt, "cloud", None) or stt
    client = getattr(target, "client", None)
    if client is None:
        return
    for method in ("aclose", "close"):
        fn = getattr(client, method, None)
        if callable(fn):
            with contextlib.suppress(Exception):
                res = fn()
                if asyncio.iscoroutine(res):
                    await res
            return


async def main(cfg: Config | None = None) -> None:
    """Boot and run `vesperd` until `SIGINT` or `SIGTERM`, then tear down cleanly."""
    # 1. Config, logging, state dir, loopback check
    cfg = cfg or load_config()
    ensure_loopback(cfg.api.host)
    cfg.state_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(str(cfg.state_dir / "daemon.jsonl"))
    logging.getLogger("httpx").setLevel(logging.WARNING)

    loop = asyncio.get_running_loop()
    shutdown = asyncio.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(sig, shutdown.set)

    # 2. Bus, state machine, frame hub
    bus = EventBus()
    state = StateMachine(bus)
    hub = FrameHub()
    wake_q = hub.subscribe("wake")

    # 3. Phase 2 state DB, handler registry, dispatcher, checkpointer, and agent backend
    db = Db(cfg.data_dir / "vesper.db")
    db_path = cfg.state_dir / "checkpoints.sqlite"
    conn = await aiosqlite.connect(db_path)
    mic_sup: MicSupervisor | None = None
    wake_logger: WakeLogger | None = None
    stt: Any = None
    session: Session | None = None
    supervisor: Supervisor | None = None
    prompts: Prompts | None = None
    backends: Any = None
    try:
        await db.open()
        audit = AuditLog(db)
        undo = UndoLog(db)
        sessions = SessionIds(idle_s=cfg.session.idle_s)
        prompts = Prompts(bus, state)
        prefs = Prefs(db)
        job_store = JobStore(db)
        job_runner = JobRunner(job_store, bus, cfg.scheduler)
        working_set = WorkingSet(ttl_s=cfg.files.working_set_ttl_s)
        if cfg.features.files:
            cleanup_partial_files(cfg.files.allowed_roots)
        if cfg.features.scheduler:
            warm_dateparser_in_background()
        entity_store = EntityStore.from_config(cfg, db)
        index_refresher = IndexRefresher(entity_store, bus)

        _desktop, backends = select_backend(override=cfg.desktop.override)
        registry = Registry()
        register_time_handlers(registry)
        register_calc_handlers(registry)
        register_placeholders(
            registry,
            skip_search_files=cfg.features.files,
            skip_set_reminder=cfg.features.scheduler,
        )
        register_session_handlers(
            registry,
            sessions,
            on_new=working_set.clear,
            on_command_start=(
                (
                    lambda: (
                        session.start_command_session()
                        if session is not None
                        else False
                    )
                )
                if cfg.features.command_session
                else None
            ),
            on_command_end=(
                (lambda: session.end_command_session() if session is not None else None)
                if cfg.features.command_session
                else None
            ),
        )
        if cfg.features.system_handlers:
            register_system_handlers(registry, backends, entity_store, cfg)
        if cfg.features.windows:
            register_window_handlers(registry, backends)
        if cfg.features.files:
            register_file_handlers(registry, entity_store, working_set, cfg, backends)
        if cfg.features.scheduler:
            register_reminder_handlers(registry, prefs, job_store, job_runner)

        speaker_verifier = None
        if cfg.features.speaker_verify:
            from pathlib import Path

            sp_model = Path(cfg.speaker.model).expanduser()
            if sp_model.exists():
                from ..audio.speaker import SpeakerVerifier

                speaker_verifier = SpeakerVerifier(
                    sp_model,
                    cfg.speaker.voiceprint_path,
                    threshold=cfg.speaker.threshold,
                    min_audio_s=cfg.speaker.min_audio_s,
                )
            else:
                log.warning(
                    "features.speaker_verify is enabled but model is missing",
                    extra={"data": {"model": str(sp_model)}},
                )

        dispatcher = Dispatcher(
            registry,
            prompts,
            bus,
            audit,
            undo,
            confirm_s=cfg.prompts.confirm_s,
            select_s=cfg.prompts.select_s,
            ask_s=cfg.timeouts.follow_up_s,
            verify_speaker=(
                speaker_verifier.verify_turn if speaker_verifier is not None else None
            ),
            speaker_verify_enabled=cfg.features.speaker_verify,
        )
        if cfg.features.files:
            register_undo_handler(registry, dispatcher, undo)
        registry.apply_backend(backends)

        slot_registry = default_slot_registry()
        entity_store.register_slot_resolvers(
            slot_registry, working_set=working_set, cfg=cfg
        )
        register_window_slot_resolver(slot_registry, backends)
        skip_intents: frozenset[str] = frozenset()
        if not cfg.features.system_handlers:
            skip_intents |= SYSTEM_HANDLER_INTENT_FILES
        if not cfg.features.windows:
            skip_intents |= WINDOW_INTENT_FILES
        if not cfg.features.files:
            skip_intents |= FILE_INTENT_FILES
        if not cfg.features.scheduler:
            skip_intents |= SCHEDULER_INTENT_FILES
        if not cfg.features.command_session:
            skip_intents |= COMMAND_SESSION_INTENT_FILES
        intents = load_intents(None, registry, slot_registry, skip_files=skip_intents)

        async def _has_awaiting_ack() -> bool:
            return bool(await job_store.list_awaiting_ack())

        def _in_command_session() -> bool:
            return session.in_command_session if session is not None else False

        router = Tier1Router(
            intents,
            slot_registry,
            prompts,
            bus,
            select_s=cfg.prompts.select_s,
            guards={
                "awaiting_ack": _has_awaiting_ack,
                "in_command_session": _in_command_session,
            },
        )

        semantic_router: SemanticRouter | None = None
        if cfg.features.semantic_router and cfg.router.embed_model:
            from pathlib import Path

            embed_dir = Path(cfg.router.embed_model).expanduser()
            if embed_dir.exists():
                try:
                    embedder = OnnxEmbedder(embed_dir)
                    semantic_router = SemanticRouter(
                        intents,
                        embedder,
                        prompts,
                        bus,
                        db=db,
                        accept=cfg.router.accept,
                        ask=cfg.router.ask,
                        select_s=cfg.prompts.select_s,
                        guards={"awaiting_ack": _has_awaiting_ack},
                    )
                except Exception as exc:  # noqa: BLE001
                    log.warning("SemanticRouter disabled at startup: %r", exc)
            else:
                log.warning(
                    "SemanticRouter model not found at %s; Tier 2 disabled", embed_dir
                )

        saver = AsyncSqliteSaver(conn)
        await saver.setup()
        tools = tools_for_profile(registry, dispatcher, "core")
        agent = LangChainBackend(cfg, tools, saver, sessions=sessions)
        backend = CompositeBackend(
            router,
            dispatcher,
            agent,
            prompts,
            bus,
            cfg.features,
            semantic_router=semantic_router,
        )

        # 4. Supervisor, STT, cue, wake logger, session
        wake_stats = WakeStats()
        wake_logger = WakeLogger(cfg.wakeword.log_dir, keep=cfg.wakeword.max_clips)
        wake_logger.start()
        supervisor = Supervisor(
            cfg,
            bus,
            state,
            backend,
            on_before_idle=lambda: drain(wake_q),
            sessions=sessions,
        )
        stt = _build_stt(
            cfg,
            bus,
            intents=intents,
            entity_store=entity_store,
            router=router,
        )
        if not cfg.wakeword.cue_wav.exists():
            with contextlib.suppress(OSError):
                generate_cue_wav(cfg.wakeword.cue_wav)
        if not cfg.wakeword.tick_wav.exists():
            with contextlib.suppress(OSError):
                generate_tick_wav(cfg.wakeword.tick_wav)
        cue = Cue(cfg.wakeword.cue_wav)
        tick_cue = Cue(cfg.wakeword.tick_wav)
        mic_sup = MicSupervisor(loop, hub, bus, device_index=cfg.device_index)
        session = Session(
            cfg,
            bus,
            state,
            hub,
            mic_sup,
            stt,
            supervisor,
            cue,
            wake_logger=wake_logger,
            wake_stats=wake_stats,
            tick_cue=tick_cue,
        )
        supervisor._listen_reply = session.listen_for_reply
        supervisor._rest_state_fn = session.rest_state
        supervisor._on_turn_done = session.on_turn_done
        prompts._listen_reply = session.listen_for_reply

        # 5. Load wake model (if installed) and start mic thread
        wake_model = None
        if cfg.wakeword.model.exists():
            wake_model = load_model(cfg.wakeword.model)
            bus.emit(
                Event(
                    type=EventType.HEALTH,
                    data={"component": "wakeword", "status": "ok"},
                )
            )
        else:
            log.warning(
                "wakeword model not found at %s; wake-word detection disabled",
                cfg.wakeword.model,
            )
            bus.emit(
                Event(
                    type=EventType.HEALTH,
                    data={"component": "wakeword", "status": "disabled"},
                )
            )
        mic_sup.start()

        # 6. Recover any threads left parked before restart
        recovered = await recover_pending_threads(backend, bus, sessions=sessions)
        if recovered:
            log.info("recovered %d pending thread(s): %s", len(recovered), recovered)

        # 7. Local API & uvicorn server
        token = make_token(cfg.api.token_file)

        async def _on_ack_reminder(job_id: str | None) -> None:
            if job_id:
                await job_store.ack(job_id)
            else:
                pending = await job_store.list_awaiting_ack()
                if pending:
                    await job_store.ack(pending[0].id)
            job_runner.wake()

        async def _on_snooze_reminder(job_id: str | None, minutes: int) -> None:
            from datetime import timedelta

            target_id = job_id
            if not target_id:
                pending = await job_store.list_awaiting_ack()
                if pending:
                    target_id = pending[0].id
            if target_id:
                await job_store.snooze(
                    target_id, job_store.now_utc() + timedelta(minutes=max(1, minutes))
                )
                job_runner.wake()

        def _on_new_session() -> None:
            sessions.new("user_command")
            working_set.clear()

        app = build_app(
            cfg,
            bus,
            state,
            supervisor,
            token,
            on_ptt=session.on_ptt,
            on_cancel=session.cancel,
            prompts=prompts,
            on_new_session=_on_new_session,
            prefs=prefs,
            on_ack_reminder=_on_ack_reminder,
            on_snooze_reminder=_on_snooze_reminder,
            on_start_command_session=session.start_command_session,
            on_end_command_session=session.end_command_session,
        )
        server = _NoSignalServer(
            uvicorn.Config(
                app, host=cfg.api.host, port=cfg.api.port, log_level="warning"
            )
        )

        async with asyncio.TaskGroup() as tg:
            health_task = tg.create_task(_model_health_loop(cfg, bus, shutdown))
            stats_task = tg.create_task(_wake_stats_loop(wake_stats, shutdown))
            index_task = tg.create_task(index_refresher.loop(shutdown))
            sched_task = (
                tg.create_task(job_runner.loop(shutdown))
                if cfg.features.scheduler
                else None
            )
            embed_task = (
                tg.create_task(semantic_router.build_index())
                if semantic_router is not None
                else None
            )
            wake_task = (
                tg.create_task(
                    wake_consumer(
                        wake_q,
                        wake_model,
                        state,
                        cfg.wakeword,
                        session.on_wake,
                        wake_stats,
                        on_near_miss=(
                            wake_logger.submit_near_miss
                            if cfg.wakeword.save_clips
                            else None
                        ),
                    )
                )
                if wake_model is not None
                else None
            )

            async def _serve_and_stop() -> None:
                try:
                    await server.serve()
                finally:
                    shutdown.set()

            async def _watch_shutdown() -> None:
                await shutdown.wait()
                server.should_exit = True
                if wake_task is not None:
                    wake_task.cancel()
                health_task.cancel()
                stats_task.cancel()
                index_task.cancel()
                if sched_task is not None:
                    sched_task.cancel()
                if embed_task is not None:
                    embed_task.cancel()

            tg.create_task(_serve_and_stop())
            tg.create_task(_watch_shutdown())
    finally:
        # 8. Graceful shutdown: cancel active work, stop mic, close DBs & STT
        if prompts is not None:
            prompts.cancel_turn()
        if session is not None:
            session.cancel()
            if session._task is not None:
                with contextlib.suppress(BaseException):
                    await asyncio.wait_for(session._task, timeout=2.0)
        if supervisor is not None:
            supervisor.cancel()
            if supervisor._task is not None:
                with contextlib.suppress(BaseException):
                    await asyncio.wait_for(supervisor._task, timeout=2.0)
        if mic_sup is not None:
            mic_sup.stop()
        if wake_logger is not None:
            wake_logger.stop()
        if stt is not None:
            await _close_stt(stt)
        if backends is not None and backends.windows is not None:
            aclose = getattr(backends.windows, "aclose", None)
            if callable(aclose):
                with contextlib.suppress(Exception):
                    await aclose()
        with contextlib.suppress(Exception):
            await db.close()
        with contextlib.suppress(Exception):
            await conn.close()


if __name__ == "__main__":
    asyncio.run(main())
