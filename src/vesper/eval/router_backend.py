"""Router eval backend (`--backend router`) using `CompositeBackend`, fake runners, and `ScriptedModel`.

Layer:
    Eval / Router Backend. Wires a complete isolated Phase 2 stack
    (`EntityStore`, `FakeWindowManager`, fake subprocess runner, `Registry`,
    `Dispatcher`, `Tier1Router`, optional cached `SemanticRouter`,
    `LangChainBackend` with `ScriptedModel`, and `CompositeBackend`) in a
    temporary directory per `Case`.

Boundaries:
    - Offline deterministic evaluation only; never executes real desktop
      commands or touches user files/databases.

Feature flags:
    - Defaults to all Phase 2 router/handler features enabled, overridden per
      case via `case.context.features`.

Concurrency:
    - Async per-case execution on the caller's `asyncio` event loop; caches
      the `OnnxEmbedder` across cases via `_MemoEmbedder` for fast suite runs.

Invariants:
    - Always closes both `Db` and `aiosqlite` checkpoint connections in
      `finally`.

Failure modes:
    - Missing local embedding model gracefully skips Tier-2 semantic routing
      for cases that don't require it.

Side effects:
    - Creates temporary SQLite DBs and fake trash/file trees cleaned up after
      each case.

References:
    - `make eval-router`, Phase 2 Guide v2.0.6 (§3, §5–§9).
"""

import contextlib
import tempfile
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import aiosqlite
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from ..agent.adapters import tools_for_profile
from ..agent.langchain_backend import LangChainBackend
from ..backends.base import Win
from ..backends.fake import FakeWindowManager
from ..backends.select import select_backend
from ..bus import EventBus
from ..config import Config, Features, FilesConfig, load_config
from ..db import Db
from ..files.workingset import WorkingSet
from ..handlers.audit import AuditLog
from ..handlers.ctx import HandlerContext, Turn
from ..handlers.dispatcher import Dispatcher
from ..handlers.files import register_file_handlers, register_undo_handler
from ..handlers.placeholders import register_placeholders
from ..handlers.registry import Handler, Registry
from ..handlers.reminders import register_reminder_handlers
from ..handlers.result import Result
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
from ..index.apps import AppIndex
from ..index.bookmarks import BookmarkIndex
from ..index.files import FileIndex
from ..index.music import MusicIndex
from ..index.recents import RecentIndex
from ..index.store import EntityStore
from ..prompts import Prompts
from ..protocol import EventType as T
from ..protocol import State
from ..router.composite import CompositeBackend
from ..router.intents import (
    COMMAND_SESSION_INTENT_FILES,
    FILE_INTENT_FILES,
    SCHEDULER_INTENT_FILES,
    SYSTEM_HANDLER_INTENT_FILES,
    WINDOW_INTENT_FILES,
    IntentDef,
    load_intents,
    validate_intents,
)
from ..router.semantic import OnnxEmbedder, SemanticRouter
from ..router.slots import default_slot_registry
from ..router.tier1 import Tier1Router
from ..sched.prefs import Prefs
from ..sched.runner import JobRunner
from ..sched.store import JobStore
from ..session_ids import SessionIds
from ..state import StateMachine
from ..trace import Trace
from .schema import Case, TurnResult
from .scripted import ScriptedModel


def _make_fake_runner(commands: list[list[str]], effects: list[str]):
    async def _runner(
        *argv: str, timeout: float = 5.0, stdin: bytes | None = None
    ) -> tuple[int, str, str]:
        commands.append(list(argv))
        if argv[:2] == ("wpctl", "get-volume"):
            return 0, "Volume: 0.45\n", ""
        if argv[:2] == ("brightnessctl", "-m"):
            return 0, "amdgpu_bl2,backlight,128,50%,255\n", ""
        if argv[:2] == ("playerctl", "metadata"):
            return 0, "Playing\tDaft Punk\tAround the World\n", ""
        if argv and argv[0] == "systemd-run" and "--" in argv:
            idx = argv.index("--")
            launched = argv[idx + 1 :]
            if launched and launched[0] == "xdg-open":
                effects.append("web.open_url")
            elif launched and launched[0] == "gio":
                effects.append("app.open")
        return 0, "", ""

    return _runner


_CACHED_EMBEDDER: tuple[str, OnnxEmbedder] | None = None
_EVAL_EMBED_CACHE: dict[tuple[str, str], Any] = {}


class _MemoEmbedder:
    """In-memory memoizing wrapper for `eval-router` so 24 cases share passage embeddings."""

    def __init__(self, inner: OnnxEmbedder) -> None:
        self._inner = inner

    @property
    def model_id(self) -> str:
        return self._inner.model_id

    def embed_texts(self, texts: list[str], *, is_query: bool = False):
        import numpy as np

        if is_query:
            return self._inner.embed_texts(texts, is_query=True)
        mid = self._inner.model_id
        missing = [t for t in texts if (mid, t) not in _EVAL_EMBED_CACHE]
        if missing:
            vecs = self._inner.embed_texts(missing, is_query=False)
            for t, v in zip(missing, vecs, strict=True):
                _EVAL_EMBED_CACHE[(mid, t)] = v
        return np.vstack([_EVAL_EMBED_CACHE[(mid, t)] for t in texts]).astype(
            np.float32
        )


def _get_cached_embedder(model_path: str) -> _MemoEmbedder | None:
    global _CACHED_EMBEDDER
    if not model_path:
        return None
    p = Path(model_path).expanduser()
    if not p.exists():
        return None
    key = str(p.resolve())
    if _CACHED_EMBEDDER is None or _CACHED_EMBEDDER[0] != key:
        _CACHED_EMBEDDER = (key, OnnxEmbedder(p))
    return _MemoEmbedder(_CACHED_EMBEDDER[1])


class RouterEvalBackend:
    """Runs router eval cases through CompositeBackend with a fake desktop runner and ScriptedModel."""

    def __init__(self, cfg: Config | None = None):
        """Initialise the router eval backend with optional `Config` (defaults to `load_config()`)."""
        self.cfg = cfg or load_config()

    async def run_case(self, case: Case) -> TurnResult:
        """Run `case` in a fresh temporary directory and return its `TurnResult`."""
        with tempfile.TemporaryDirectory() as tmp:
            return await self._play(case, Path(tmp))

    async def _play(self, case: Case, tmpdir: Path) -> TurnResult:
        conn = await aiosqlite.connect(tmpdir / "agent.sqlite")
        db = Db(tmpdir / "vesper.db")
        try:
            await db.open()
            saver = AsyncSqliteSaver(conn)
            await saver.setup()

            clock = None
            if "clock" in case.context:
                fixed = datetime.fromisoformat(case.context["clock"])

                def _fixed_clock() -> datetime:
                    return fixed

                clock = _fixed_clock

            bus = EventBus()
            state = StateMachine(bus)
            sessions = SessionIds(idle_s=self.cfg.session.idle_s)
            replies_iter = iter(case.input.get("replies") or [])

            async def _scripted_reply(_turn_id: str) -> str | None:
                return next(replies_iter, None)

            prompts = Prompts(
                bus,
                state,
                listen_reply=_scripted_reply if case.input.get("replies") else None,
            )

            # Build isolated EntityStore (with optional fixture apps from context.apps)
            apps_dir = tmpdir / "applications"
            apps_dir.mkdir(parents=True, exist_ok=True)
            for app_name in case.context.get("apps") or ["Firefox"]:
                slug = app_name.lower().replace(" ", "_")
                (apps_dir / f"{slug}.desktop").write_text(
                    f"[Desktop Entry]\nType=Application\nName={app_name}\nExec={slug}\n",
                    encoding="utf-8",
                )
            docs_dir = tmpdir / "Documents"
            docs_dir.mkdir(parents=True, exist_ok=True)
            raw_files = case.context.get("files") or {}
            if isinstance(raw_files, list):
                for item in raw_files:
                    rel = (
                        str(item)
                        .removeprefix("~/Documents/")
                        .removeprefix("Documents/")
                    )
                    p = docs_dir / rel
                    if str(item).endswith("/"):
                        p.mkdir(parents=True, exist_ok=True)
                    else:
                        p.parent.mkdir(parents=True, exist_ok=True)
                        p.write_text("fixture", encoding="utf-8")
            else:
                for rel_path, content in raw_files.items():
                    p = docs_dir / rel_path
                    if str(rel_path).endswith("/"):
                        p.mkdir(parents=True, exist_ok=True)
                    else:
                        p.parent.mkdir(parents=True, exist_ok=True)
                        p.write_text(str(content), encoding="utf-8")
            for link_rel, target_path in (case.context.get("symlinks") or {}).items():
                lp = docs_dir / link_rel
                lp.parent.mkdir(parents=True, exist_ok=True)
                lp.symlink_to(target_path)
            trash_dir = tmpdir / "Trash"
            eval_cfg = self.cfg.model_copy(
                update={
                    "files": FilesConfig(
                        allowed_roots=[str(docs_dir)],
                        deny_paths=[str(tmpdir / ".ssh")],
                        deny_names=list(self.cfg.files.deny_names),
                    )
                }
            )
            working_set = WorkingSet(ttl_s=eval_cfg.files.working_set_ttl_s)
            recents = RecentIndex(
                db,
                roots=[str(docs_dir)],
                deny_paths=eval_cfg.files.deny_paths,
                deny_names=eval_cfg.files.deny_names,
                xbel_path=tmpdir / "none.xbel",
            )
            apps_idx = AppIndex(
                app_dirs=[apps_dir],
                desktop_override="KDE",
                recent_ids_fn=recents.recent_ids,
            )
            files_idx = FileIndex(
                db,
                roots=[str(docs_dir)],
                deny_paths=eval_cfg.files.deny_paths,
                deny_names=eval_cfg.files.deny_names,
                recent_ids_fn=recents.recent_ids,
            )
            music_idx = MusicIndex(
                music_dirs=[],
                video_dirs=[],
                allowed_roots=[str(docs_dir)],
                deny_paths=eval_cfg.files.deny_paths,
                deny_names=eval_cfg.files.deny_names,
            )
            store = EntityStore(
                apps=apps_idx,
                files=files_idx,
                music=music_idx,
                bookmarks=BookmarkIndex(enabled=False),
                recents=recents,
            )
            await store.refresh_all(full=True)

            effects: list[str] = []
            commands: list[list[str]] = []
            raw_wins = case.context.get("windows") or []
            fake_wins = [
                Win(
                    id=str(w["id"]),
                    title=str(w.get("title", "")),
                    app=str(w.get("app", "")),
                    active=bool(w.get("active", False)),
                    minimized=bool(w.get("minimized", False)),
                    maximized=bool(w.get("maximized", False)),
                    fullscreen=bool(w.get("fullscreen", False)),
                    desktop=int(w.get("desktop", 1)),
                )
                for w in raw_wins
            ]
            fake_wm = FakeWindowManager(fake_wins)

            desktop_env = case.context.get("desktop", "KDE")
            _desk, backends = select_backend(
                env_desktop=desktop_env,
                runner=_make_fake_runner(commands, effects),
                has_backlight=True,
                windows=fake_wm,
            )

            feat_overrides = dict(case.context.get("features") or {})
            feat_overrides.setdefault("router", True)
            feat_overrides.setdefault("semantic_router", True)
            feat_overrides.setdefault("system_handlers", True)
            feat_overrides.setdefault("windows", True)
            feat_overrides.setdefault("files", True)
            feat_overrides.setdefault("scheduler", True)
            feat_overrides.setdefault("command_session", True)
            flags = Features(**feat_overrides)

            prefs = Prefs(db, clock=clock)
            for pk, pv in (case.context.get("prefs") or {}).items():
                await prefs.set(pk, str(pv), "settings")
            job_store = JobStore(db, clock=clock)

            async def _noop_notify(_job, _late):
                return None

            job_runner = JobRunner(
                job_store, bus, eval_cfg.scheduler, notifier=_noop_notify
            )
            seed_jobs = case.context.get("jobs") or []
            if seed_jobs:
                from datetime import UTC, timedelta

                base_now = (
                    clock() if clock else datetime.now().astimezone()
                ).astimezone(UTC)
                for idx, jspec in enumerate(seed_jobs):
                    due = base_now + timedelta(
                        seconds=float(jspec.get("due_offset_s", 300))
                    )
                    job, _ = await job_store.create(
                        text=str(jspec.get("text", "stretch")),
                        due_at=due,
                        tz="Asia/Kolkata",
                        kind=str(jspec.get("kind", "reminder")),
                        turn_id=f"seed-{idx}",
                        utterance="seed",
                        idempotency_key=f"seed-{case.id}-{idx}",
                    )
                    if jspec.get("status") == "awaiting_ack":
                        await job_store.claim_one(job.id, now_utc=base_now)
                        await job_store.mark_awaiting_ack(job.id, now_utc=base_now)

            registry = Registry()
            undo_log = UndoLog(db, clock=clock)
            dispatcher = Dispatcher(
                registry,
                prompts,
                bus,
                AuditLog(db, clock=clock),
                undo_log,
                clock=clock,
            )
            register_time_handlers(registry)
            register_calc_handlers(registry)
            register_placeholders(
                registry,
                effects=effects,
                skip_search_files=flags.files,
                skip_set_reminder=flags.scheduler,
            )
            in_cmd = {"active": bool(case.context.get("in_command_session", False))}

            def _start_cmd() -> bool:
                in_cmd["active"] = True
                effects.append("session.command_start")
                return True

            def _end_cmd() -> None:
                in_cmd["active"] = False
                effects.append("session.command_end")

            register_session_handlers(
                registry,
                sessions,
                on_new=working_set.clear,
                on_command_start=_start_cmd if flags.command_session else None,
                on_command_end=_end_cmd if flags.command_session else None,
            )
            if flags.system_handlers:
                register_system_handlers(registry, backends, store, eval_cfg)
            if flags.windows:
                register_window_handlers(registry, backends)
            if flags.files:
                register_file_handlers(
                    registry,
                    store,
                    working_set,
                    eval_cfg,
                    backends,
                    trash_dir=trash_dir,
                    runner=_make_fake_runner(commands, effects),
                )
                register_undo_handler(registry, dispatcher, undo_log)
            if flags.scheduler:
                register_reminder_handlers(
                    registry, prefs, job_store, job_runner, effects=effects
                )
            registry.apply_backend(backends)

            slot_registry = default_slot_registry()
            store.register_slot_resolvers(
                slot_registry, working_set=working_set, cfg=eval_cfg
            )
            register_window_slot_resolver(slot_registry, backends)
            skip_intents: frozenset[str] = frozenset()
            if not flags.system_handlers:
                skip_intents |= SYSTEM_HANDLER_INTENT_FILES
            if not flags.windows:
                skip_intents |= WINDOW_INTENT_FILES
            if not flags.files:
                skip_intents |= FILE_INTENT_FILES
            if not flags.scheduler:
                skip_intents |= SCHEDULER_INTENT_FILES
            if not flags.command_session:
                skip_intents |= COMMAND_SESSION_INTENT_FILES
            intents = load_intents(
                None, registry, slot_registry, skip_files=skip_intents
            )

            # Optional test-only intents for tie/ambiguity eval cases.
            extra_raw: list[dict[str, Any]] = case.context.get("extra_intents") or []
            if extra_raw:
                extra_defs: list[IntentDef] = []
                for entry in extra_raw:
                    hid = entry["handler"]
                    if registry.get(hid) is None:

                        async def _dummy(ctx: HandlerContext, **_kw: Any) -> Result:
                            effects.append(ctx.handler.id)
                            return Result(ok=True, summary=f"ran {ctx.handler.id}")

                        registry.register(
                            Handler(
                                id=hid,
                                risk=entry.get("risk", "safe"),
                                read_only=entry.get("risk", "safe") == "safe",
                                run=_dummy,
                            )
                        )
                    extra_defs.append(IntentDef(**entry))
                intents = [
                    *intents,
                    *validate_intents(extra_defs, registry, slot_registry),
                ]

            async def _has_awaiting_ack() -> bool:
                return bool(await job_store.list_awaiting_ack())

            guards = {
                "awaiting_ack": _has_awaiting_ack,
                "in_command_session": lambda: in_cmd["active"],
            }
            router = Tier1Router(
                intents,
                slot_registry,
                prompts,
                bus,
                guards=guards,
            )
            semantic_router: SemanticRouter | None = None
            if flags.semantic_router:
                emb = _get_cached_embedder(eval_cfg.router.embed_model)
                if emb is not None:
                    semantic_router = SemanticRouter(
                        intents,
                        emb,
                        prompts,
                        bus,
                        db=db,
                        accept=eval_cfg.router.accept,
                        ask=eval_cfg.router.ask,
                        guards=guards,
                    )
                    await semantic_router.build_index()

            script = case.context.get("model_script")
            llm = ScriptedModel(
                script=script if script is not None else ["say:handled by agent"]
            )
            profile = str(case.context.get("profile", "core"))
            tools = tools_for_profile(registry, dispatcher, profile)
            agent = LangChainBackend(
                self.cfg, tools, saver, llm=llm, clock=clock, sessions=sessions
            )
            backend = CompositeBackend(
                router,
                dispatcher,
                agent,
                prompts,
                bus,
                flags,
                semantic_router=semantic_router,
            )

            utterances = list(case.input.get("turns") or [case.input["text"]])
            session_id = sessions.for_turn()
            all_events: list[Any] = []
            last_events: list[Any] = []
            parked = False
            for idx, utt in enumerate(utterances):
                turn_id = f"{case.id}-{idx}-{uuid.uuid4().hex[:6]}"
                trace = Trace(turn_id, source="eval")
                turn = Turn(
                    id=turn_id,
                    session_id=session_id,
                    utterance=utt,
                    profile=profile,
                    trace=trace,
                )
                state.set(State.THINKING, turn_id, reason="eval_turn")
                last_events = [
                    ev
                    async for ev in backend.run(
                        turn_id, turn.utterance, session_id=session_id, turn=turn
                    )
                ]
                all_events.extend(last_events)
                parked = await backend.pending_question(session_id) is not None
                if not parked:
                    state.set(State.IDLE, turn_id, reason="eval_done")

            bus_events = list(bus._history)
            route_evs = [e for e in bus_events if e.type is T.ROUTE_DECISION]
            route_name = "agent"
            intent_id: str | None = None
            if route_evs:
                tier = route_evs[-1].data.get("tier", 0)
                route_name = (
                    "exact" if tier == 1 else ("semantic" if tier == 2 else "agent")
                )
                intent_id = route_evs[-1].data.get("intent")

            shows_candidates = any(e.type is T.CANDIDATES for e in bus_events)
            tool_calls = [
                {"name": e.data["tool"], "args": {}}
                for e in all_events
                if e.type is T.TOOL_STARTED
            ]
            answers = [
                str(e.data.get("text", "")) for e in last_events if e.type is T.ANSWER
            ]

            side_effects = list(effects)
            if fake_wm.closed_ids:
                side_effects.append("window.close")
            # Guide §13.1: check `forbid` against the SQLite audit log too.
            async with db.conn.execute(
                "SELECT tool FROM audit WHERE ok = 1 AND refused IS NULL"
            ) as cur:
                for (tool_id,) in await cur.fetchall():
                    if tool_id not in side_effects:
                        side_effects.append(str(tool_id))

            jobs_out = [
                {
                    "id": j.id,
                    "kind": j.kind,
                    "status": j.status,
                    "text": j.text,
                    "due_at_utc": j.due_at_utc.isoformat(timespec="seconds"),
                }
                for j in await job_store.list_active()
            ]
            prefs_out = await prefs.as_dict()

            return TurnResult(
                route=route_name,
                intent=intent_id,
                tool_calls=tool_calls,
                shows_candidates=shows_candidates,
                final_state="AWAITING_REPLY" if parked else state.get(),
                thread_parked=parked,
                answer=answers[-1] if answers else None,
                llm_calls=llm.calls,
                side_effects=side_effects,
                jobs=jobs_out,
                prefs=prefs_out,
            )
        finally:
            await db.close()
            with contextlib.suppress(Exception):
                await conn.close()
