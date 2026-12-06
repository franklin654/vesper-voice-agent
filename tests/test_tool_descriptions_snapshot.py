"""Snapshot guard for model-facing tool descriptions, arg schemas, and protocol JSON schema.

Docstrings on `@handler` functions, `ask_user`, Pydantic `args_model` classes,
and `protocol.py` models are model-facing or wire-facing contracts. This test
ensures they stay byte-identical across documentation-only changes.
"""

from __future__ import annotations

import asyncio
import json
import tempfile
from pathlib import Path
from typing import Any

from vesper.agent.hitl import ask_user
from vesper.backends.select import select_backend
from vesper.bus import EventBus
from vesper.config import Config
from vesper.db import Db
from vesper.files.workingset import WorkingSet
from vesper.handlers.audit import AuditLog
from vesper.handlers.dispatcher import Dispatcher
from vesper.handlers.files import register_file_handlers, register_undo_handler
from vesper.handlers.placeholders import register_placeholders
from vesper.handlers.registry import Handler, Registry
from vesper.handlers.reminders import register_reminder_handlers
from vesper.handlers.session import register_session_handlers
from vesper.handlers.system import (
    register_calc_handlers,
    register_system_handlers,
    register_time_handlers,
)
from vesper.handlers.undo import UndoLog
from vesper.handlers.windows import register_window_handlers
from vesper.index.store import EntityStore
from vesper.prompts import Prompts
from vesper.protocol import Command, Event
from vesper.sched.prefs import Prefs
from vesper.sched.runner import JobRunner
from vesper.sched.store import JobStore
from vesper.session_ids import SessionIds
from vesper.state import StateMachine

REPO_ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT_PATH = REPO_ROOT / "tests" / "snapshots" / "tool_descriptions.json"
PROTOCOL_SCHEMA_PATH = REPO_ROOT / "docs" / "protocol.schema.json"


def _serialise_handlers(registry: Registry) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for h in sorted(registry.all(), key=lambda item: item.id):
        out[h.id] = _serialise_handler(h)
    return out


def _serialise_handler(h: Handler) -> dict[str, Any]:
    return {
        "model_name": Registry.model_name(h),
        "description": h.description,
        "args_schema": (
            h.args_model.model_json_schema() if h.args_model is not None else None
        ),
    }


async def _collect_snapshot() -> dict[str, Any]:
    cfg = Config()
    with tempfile.TemporaryDirectory(prefix="vesper-snapshot-") as tmp:
        tmp_path = Path(tmp)
        db = Db(tmp_path / "vesper.db")
        await db.open()
        try:
            bus = EventBus()
            prompts = Prompts(bus, StateMachine(bus))
            sessions = SessionIds()
            working_set = WorkingSet()
            _desktop, backends = select_backend(override="fake")
            store = EntityStore.from_config(cfg, db)
            prefs = Prefs(db)
            job_store = JobStore(db)

            async def _noop_notify(_job: Any, _late: bool) -> None:
                return None

            job_runner = JobRunner(job_store, bus, cfg.scheduler, notifier=_noop_notify)
            undo_log = UndoLog(db)

            registry = Registry()
            dispatcher = Dispatcher(
                registry,
                prompts,
                bus,
                AuditLog(db),
                undo_log,
            )
            register_time_handlers(registry)
            register_calc_handlers(registry)
            register_session_handlers(
                registry,
                sessions,
                on_new=working_set.clear,
                on_command_start=lambda: True,
                on_command_end=lambda: None,
            )
            register_system_handlers(registry, backends, store, cfg)
            register_window_handlers(registry, backends)
            register_file_handlers(
                registry,
                store,
                working_set,
                cfg,
                backends,
                trash_dir=tmp_path / "trash",
            )
            register_undo_handler(registry, dispatcher, undo_log)
            register_reminder_handlers(registry, prefs, job_store, job_runner)

            placeholder_registry = Registry()
            register_placeholders(
                placeholder_registry,
                skip_search_files=False,
                skip_set_reminder=False,
            )

            ask_schema = (
                ask_user.args_schema.model_json_schema()
                if ask_user.args_schema is not None
                and hasattr(ask_user.args_schema, "model_json_schema")
                else None
            )

            protocol_schema = {
                "event": Event.model_json_schema(),
                "command": Command.model_json_schema(),
            }

            return {
                "handlers": _serialise_handlers(registry),
                "placeholders": _serialise_handlers(placeholder_registry),
                "ask_user": {
                    "name": ask_user.name,
                    "description": ask_user.description,
                    "args_schema": ask_schema,
                },
                "protocol_schema": protocol_schema,
            }
        finally:
            await db.close()


def _render_snapshot() -> bytes:
    payload = asyncio.run(_collect_snapshot())
    return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")


def test_tool_descriptions_and_schemas_unchanged() -> None:
    assert SNAPSHOT_PATH.exists(), f"Missing snapshot file: {SNAPSHOT_PATH}"
    expected = SNAPSHOT_PATH.read_bytes()
    actual = _render_snapshot()
    assert actual == expected, (
        "Model-facing handler descriptions, args schemas, or protocol JSON schema changed. "
        "Do not edit model-facing or wire-schema docstrings."
    )


def test_exported_protocol_schema_matches_file() -> None:
    expected = PROTOCOL_SCHEMA_PATH.read_bytes()
    schema = {
        "event": Event.model_json_schema(),
        "command": Command.model_json_schema(),
    }
    actual = json.dumps(schema, indent=2).encode("utf-8")
    assert actual == expected, (
        "docs/protocol.schema.json no longer matches Event/Command JSON schema."
    )


if __name__ == "__main__":
    SNAPSHOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    SNAPSHOT_PATH.write_bytes(_render_snapshot())
    print(f"Wrote {SNAPSHOT_PATH}")
