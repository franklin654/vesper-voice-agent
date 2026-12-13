"""Loopback-only local FastAPI HTTP and WebSocket API for Vesper thin clients.

Layer:
    Daemon / Local API. Exposes `/health` (unauthenticated), `/prefs`
    (Bearer-token authenticated), and `/ws` (token + `Origin` authenticated
    WebSocket) for `vesperctl`, the Qt popup/tray, and `vesper-tui`.

Boundaries:
    - Must NEVER bind to a non-loopback address (`ensure_loopback()` enforces
      `"localhost"` or `ipaddress.is_loopback`).
    - Disables OpenAPI/Swagger UI (`docs_url=None`, `redoc_url=None`,
      `openapi_url=None`).

Feature flags:
    - Configured via `[api]` (`host`, `port`, `token_file`, `allowed_origins`).

Concurrency:
    - Runs on the daemon's single `asyncio` event loop via `uvicorn.Server`;
      each `/ws` client gets a dedicated `EventBus` subscriber queue and
      sender task cancelled on disconnect.

Invariants:
    - Session token is generated with `secrets.token_urlsafe(32)` and written
      with strict `0600` file permissions (`make_token()`).
    - Token comparison uses `secrets.compare_digest()`.
    - Non-empty `Origin` headers must match `cfg.api.allowed_origins`.

Failure modes:
    - Invalid client command JSON or schema raises `ValidationError`, caught
      and reported to the client as an `EventType.ERROR` frame.

Side effects:
    - Writes the `0600` session token file and serves loopback HTTP/WS
      connections.

References:
    - Design v2.0.6 (Local API & security), Phase 2 Guide v2.0.6 (§1, §8).
"""

import asyncio
import ipaddress
import logging
import os
import secrets
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastapi import (
    FastAPI,
    Header,
    HTTPException,
    WebSocket,
    WebSocketDisconnect,
    WebSocketException,
    status,
)
from pydantic import BaseModel, ValidationError

from vesper.bus import EventBus
from vesper.state import StateMachine
from vesper.supervisor import Supervisor

from .config import Config
from .prompts import Prompts
from .protocol import Command, CommandType, Event, EventType, State, error

log = logging.getLogger(__name__)


def ensure_loopback(host: str) -> None:
    """Refuse to bind the local API to any non-loopback address."""
    if host == "localhost":
        return
    try:
        if ipaddress.ip_address(host).is_loopback:
            return
    except ValueError:
        pass
    raise ValueError(f"Refusing to bind local API to non-loopback host {host!r}")


def make_token(path: Path) -> str:
    """Generate a 32-byte URL-safe session token and write it to `path` with mode `0600`."""
    token = secrets.token_urlsafe(32)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(token)
    return token


class _PrefSetBody(BaseModel):
    value: str
    source: str = "settings"


def build_app(
    cfg: Config,
    bus: EventBus,
    state: StateMachine,
    supervisor: Supervisor,
    token: str,
    on_ptt,
    on_cancel: Callable[[], None] | None = None,
    prompts: Prompts | None = None,
    on_new_session: Callable[[], Any] | None = None,
    prefs: Any = None,
    on_ack_reminder: Callable[[str | None], Any] | None = None,
    on_snooze_reminder: Callable[[str | None, int], Any] | None = None,
    on_start_command_session: Callable[[], Any] | None = None,
    on_end_command_session: Callable[[], Any] | None = None,
) -> FastAPI:
    """Build the loopback-only FastAPI app wiring `/health`, `/prefs`, and `/ws`.

    Raises:
        ValueError: If `cfg.api.host` is not a loopback address.
    """
    ensure_loopback(cfg.api.host)
    app = FastAPI(title="vesper", docs_url=None, redoc_url=None, openapi_url=None)

    def _require_token(authorization: str | None) -> None:
        supplied = ""
        if authorization and authorization.startswith("Bearer "):
            supplied = authorization[len("Bearer ") :].strip()
        if not secrets.compare_digest(supplied, token):
            raise HTTPException(status_code=401, detail="unauthorized")

    @app.get("/health")
    async def health():
        return {"ok": True, "state": state.get(), "seq": bus.last_seq}

    @app.get("/prefs")
    async def prefs_list(authorization: str | None = Header(default=None)):
        _require_token(authorization)
        if prefs is None:
            return {"prefs": []}
        rows = await prefs.list_all()
        return {
            "prefs": [
                {
                    "key": p.key,
                    "value": p.value,
                    "source": p.source,
                    "updated_at_utc": p.updated_at_utc,
                }
                for p in rows
            ]
        }

    @app.put("/prefs/{key:path}")
    async def prefs_set(
        key: str, body: _PrefSetBody, authorization: str | None = Header(default=None)
    ):
        _require_token(authorization)
        if prefs is None:
            raise HTTPException(status_code=503, detail="preferences unavailable")
        try:
            pref = await prefs.set(key, body.value, body.source)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "key": pref.key,
            "value": pref.value,
            "source": pref.source,
            "updated_at_utc": pref.updated_at_utc,
        }

    @app.delete("/prefs/{key:path}")
    async def prefs_delete(key: str, authorization: str | None = Header(default=None)):
        _require_token(authorization)
        if prefs is None:
            raise HTTPException(status_code=503, detail="preferences unavailable")
        deleted = await prefs.delete(key)
        return {"deleted": deleted, "key": key}

    @app.websocket("/ws")
    async def ws(sock: WebSocket):
        origin = sock.headers.get("origin")
        if origin and origin not in cfg.api.allowed_origins:
            raise WebSocketException(code=status.WS_1008_POLICY_VIOLATION)
        if not secrets.compare_digest(sock.query_params.get("token", ""), token):
            raise WebSocketException(code=status.WS_1008_POLICY_VIOLATION)
        await sock.accept()

        since = sock.query_params.get("since")
        queue, backlog = bus.subscribe(
            int(since) if since and since.isdigit() else None
        )
        sender = asyncio.create_task(_send(sock, queue, backlog, state, bus))
        try:
            async for text in sock.iter_text():
                try:
                    cmd = Command.model_validate_json(text)
                except ValidationError:
                    log.warning("rejected invalid client command")
                    if not queue.full():
                        queue.put_nowait(
                            error(
                                None,
                                "invalid_command",
                                "Invalid command payload.",
                                recoverable=True,
                            )
                        )
                    continue
                _handle(
                    cmd,
                    state,
                    supervisor,
                    on_ptt,
                    on_cancel,
                    prompts,
                    on_new_session,
                    on_ack_reminder,
                    on_snooze_reminder,
                    on_start_command_session,
                    on_end_command_session,
                    client_queue=queue,
                )
        except WebSocketDisconnect:
            pass
        except Exception:
            log.exception("client error")  # a bad client must never hurt the daemon
        finally:
            sender.cancel()
            bus.unsubscribe(queue)

    return app


"""
Run it with uvicorn programmatically (so the daemon owns the event loop):
config = uvicorn.Config(app, host=cfg.api.host, port=cfg.api.port, log_level="warning")
server = uvicorn.Server(config)
await server.serve()          # as one task among the daemon's tasks
"""


async def _send(
    sock: WebSocket,
    queue: asyncio.Queue[Event],
    backlog: list[Event],
    state: StateMachine,
    bus: EventBus,
):
    # Always start with current state so a client can resynchronise
    await sock.send_text(
        Event(
            type=EventType.STATE,
            seq=bus.last_seq,
            data={"state": state.get(), "reason": "snapshot", "snapshot": True},
        ).model_dump_json()
    )
    for ev in backlog:
        await sock.send_text(ev.model_dump_json())
    while True:
        await sock.send_text((await queue.get()).model_dump_json())


def _handle(
    cmd: Command,
    state: StateMachine,
    supervisor: Supervisor,
    on_ptt,
    on_cancel: Callable[[], None] | None = None,
    prompts: Prompts | None = None,
    on_new_session: Callable[[], Any] | None = None,
    on_ack_reminder: Callable[[str | None], Any] | None = None,
    on_snooze_reminder: Callable[[str | None, int], Any] | None = None,
    on_start_command_session: Callable[[], Any] | None = None,
    on_end_command_session: Callable[[], Any] | None = None,
    client_queue: asyncio.Queue[Event] | None = None,
) -> None:
    if cmd.type is CommandType.SUBMIT_TEXT:
        text = cmd.data.get("text", "")
        if state.get() == State.AWAITING_REPLY.value:
            if prompts is not None and prompts.has_pending():
                if (
                    not prompts.on_transcript(text)
                    and client_queue is not None
                    and not client_queue.full()
                ):
                    client_queue.put_nowait(
                        error(
                            None,
                            "unrecognized_reply",
                            "Didn't understand that reply — try a number, yes/no, or cancel.",
                            recoverable=True,
                        )
                    )
            else:
                supervisor.reply(text)  # a typed line answers the pending question
        else:
            source = cmd.data.get("source", "typed")
            if source not in ("typed", "eval"):
                source = "typed"
            supervisor.start_text_turn(text, source=source)
    elif cmd.type is CommandType.CONFIRM:
        if prompts is not None:
            prompts.resolve(cmd.data.get("prompt_id"), True)
    elif cmd.type is CommandType.DENY:
        if prompts is not None:
            prompts.resolve(cmd.data.get("prompt_id"), False)
    elif cmd.type is CommandType.SELECT_CANDIDATE:
        if prompts is not None:
            prompts.resolve(
                cmd.data.get("prompt_id"),
                {"n": cmd.data.get("n"), "id": cmd.data.get("id")},
            )
    elif cmd.type is CommandType.NEW_SESSION:
        if on_new_session is not None:
            on_new_session()
        else:
            supervisor.sessions.new("user_command")
    elif cmd.type is CommandType.CANCEL_TURN:
        if prompts is not None:
            prompts.cancel_turn()
        supervisor.cancel()
        if on_cancel is not None:
            on_cancel()
    elif cmd.type is CommandType.PUSH_TO_TALK:
        on_ptt(cmd.data.get("action", "toggle"))  # "start", "stop" or "toggle"
    elif cmd.type is CommandType.ACK_REMINDER:
        if on_ack_reminder is not None:
            res = on_ack_reminder(cmd.data.get("job_id"))
            if asyncio.iscoroutine(res):
                asyncio.create_task(res)
    elif cmd.type is CommandType.SNOOZE and on_snooze_reminder is not None:
        minutes = int(cmd.data.get("minutes", 10))
        res = on_snooze_reminder(cmd.data.get("job_id"), minutes)
        if asyncio.iscoroutine(res):
            asyncio.create_task(res)
    elif (
        cmd.type is CommandType.START_COMMAND_SESSION
        and on_start_command_session is not None
    ):
        on_start_command_session()
    elif (
        cmd.type is CommandType.END_COMMAND_SESSION
        and on_end_command_session is not None
    ):
        on_end_command_session()
