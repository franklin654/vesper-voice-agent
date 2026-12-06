"""Single handler registry shared by the deterministic router and the LLM agent.

Layer:
    Handlers / Registry. Defines `Handler` metadata and `Registry`, which
    validates risk/profile/argument invariants at registration time and maps
    between canonical handler IDs (`"volume.up"`) and LLM tool names
    (`"volume_up"`).

Boundaries:
    - Registration and lookup only; never executes handlers (all execution
      must go through `Dispatcher.call()`).
    - Reads `inspect.getdoc(fn)` as `Handler.description` (model-facing).

Feature flags:
    - None directly; feature flags control which `register_*` helpers populate
      the registry at daemon start-up.

Concurrency:
    - Populated synchronously at daemon start-up before turns begin; read-only
      lookups thereafter on the `asyncio` event loop.

Invariants:
    - `risk` must be in `VALID_RISKS` (`safe`, `reversible`, `destructive`,
      `privileged`).
    - `read_only=True` requires `risk == "safe"` (`read_only` != `safe`).
    - Handler IDs and model tool names (`[a-zA-Z0-9_-]{1,64}`) are unique.
    - Agent-visible handlers (`agent_visible=True`) may not accept raw path,
      command, URL, or address argument names or `PathLike` annotations; they
      must accept entity IDs instead or set `agent_visible=False`.
    - `apply_backend()` replaces any handler with missing `needs` adapters
      with a friendly error stub and sets `agent_visible = False`.

Failure modes:
    - Registration invariant violations raise `ValueError` at start-up
      (fail-fast).

Side effects:
    - `apply_backend()` emits `capability_missing` warning logs for missing
      desktop adapters.

References:
    - Design v2.0.6 (Single tool-call path & Risk classes), Phase 2 Guide
      v2.0.6 (§1, §5).
"""

import inspect
import logging
import os
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, get_args, get_origin

from pydantic import BaseModel

from .result import Result

log = logging.getLogger(__name__)

VALID_RISKS = ("safe", "reversible", "destructive", "privileged")
MODEL_NAME_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")

_FORBIDDEN_AGENT_ARG_NAMES = frozenset(
    {
        "path",
        "paths",
        "filepath",
        "file_path",
        "dirpath",
        "dir_path",
        "folder_path",
        "src",
        "dst",
        "source_path",
        "dest_path",
        "target_path",
        "command",
        "cmd",
        "shell",
        "shell_command",
        "argv",
        "url",
        "uri",
        "address",
        "email",
        "email_address",
        "ip",
        "host",
        "hostname",
    }
)
_FORBIDDEN_AGENT_ARG_SUFFIXES = (
    "_path",
    "_paths",
    "_url",
    "_uri",
    "_address",
    "_cmd",
    "_command",
)


def _is_path_annotation(ann: Any) -> bool:
    if ann is None or ann is inspect.Parameter.empty:
        return False
    if isinstance(ann, type) and issubclass(ann, (Path, os.PathLike)):
        return True
    origin = get_origin(ann)
    if origin is not None:
        return any(_is_path_annotation(arg) for arg in get_args(ann))
    return False


def _is_forbidden_agent_arg(name: str, ann: Any) -> bool:
    low = name.lower()
    if low in _FORBIDDEN_AGENT_ARG_NAMES or low.endswith(_FORBIDDEN_AGENT_ARG_SUFFIXES):
        return True
    return _is_path_annotation(ann)


def _extract_handler_args(h: "Handler") -> list[tuple[str, Any]]:
    if h.args_model is not None:
        return [
            (name, field.annotation)
            for name, field in h.args_model.model_fields.items()
        ]
    sig = inspect.signature(h.run)
    params = list(sig.parameters.values())
    # First positional argument of run(ctx, **args) is ctx.
    if params and params[0].kind in (
        inspect.Parameter.POSITIONAL_ONLY,
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
    ):
        params = params[1:]
    return [
        (p.name, p.annotation)
        for p in params
        if p.kind
        not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    ]


@dataclass
class Handler:
    """Metadata and callable contract for a single registered tool handler.

    Never invoke `Handler.run` directly; always execute through
    `Dispatcher.call()` so profile, risk, confirmation, timeout, undo, and
    audit policies are enforced.

    Attributes:
        id: Canonical dotted identifier (e.g. `"volume.up"`).
        risk: One of `"safe"`, `"reversible"`, `"destructive"`, `"privileged"`.
        run: Async callable `run(ctx, **args) -> Result`.
        description: Model-facing tool description (from `inspect.getdoc(run)`).
        args_model: Optional Pydantic model validating arguments and exporting
            the LLM JSON schema.
        source: Origin of the handler (`"python"`; `"mcp"` reserved for Phase 3+).
        profiles: Allowed execution profiles (e.g. `("core",)`, `"background"`).
        read_only: `True` only when the handler changes nothing; distinct from
            `risk == "safe"`.
        untrusted_output: When `True`, sets `turn.saw_untrusted = True` after
            running so subsequent non-safe calls require confirmation.
        server: Reserved for future MCP server name.
        tool_name: Reserved for future MCP tool name.
        undo: Optional legacy undo callable; reversible handlers return an
            `Inverse` inside `Result.inverse`.
        timeout_s: Per-call timeout in seconds (default `5.0`, paused while a
            human prompt is open).
        agent_visible: Whether `tools_for_profile()` exposes this handler to
            the LLM.
        model_name: Explicit LLM tool name; defaults to `id.replace(".", "_")`.
        describe: Optional sync/async callable `(args) -> str` producing the
            confirmation prompt text.
        needs: Required desktop adapter names checked by `apply_backend()`.
    """

    id: str  # "volume.up"; MCP later: "mcp.<server>.<tool>"
    risk: str  # safe | reversible | destructive | privileged
    run: Callable[..., Awaitable[Result]]  # run(ctx, **args)
    description: str = ""
    args_model: type[BaseModel] | None = None
    source: str = "python"  # python | mcp
    profiles: tuple[str, ...] = ("core",)
    read_only: bool = False  # changes nothing. NOT the same as safe
    untrusted_output: bool = False
    server: str | None = None
    tool_name: str | None = None
    undo: Callable[..., Awaitable[Result]] | None = None
    timeout_s: float = 5.0
    agent_visible: bool = True
    model_name: str | None = None  # tool name the model sees; default = id "." -> "_"
    describe: Callable[[dict[str, Any]], str | Awaitable[str]] | None = None
    needs: tuple[str, ...] = ()  # required desktop adapter names (Step 5)


class Registry:
    """Single source of truth for all handlers shared by the router and the agent.

    Implementer contract for registered handlers:
        - Accept `ctx: HandlerContext` as the first argument and return a
          `Result` with a short, speakable `summary`.
        - Reversible actions (`risk="reversible"`) should populate
          `Result.inverse` so `Dispatcher` records an `UndoLog` entry.
        - Agent-visible handlers must use entity IDs rather than raw paths,
          commands, or URLs (enforced by `register()`).

    Example:
        ```python
        registry = Registry()

        @registry.handler("time.now", risk="safe", read_only=True)
        async def time_now(ctx: HandlerContext) -> Result:
            return Result(ok=True, summary=ctx.now().strftime("%H:%M"))
        ```
    """

    def __init__(self) -> None:
        """Initialise an empty handler registry."""
        self._by_id: dict[str, Handler] = {}
        self._by_model_name: dict[str, Handler] = {}

    @staticmethod
    def model_name(h: Handler) -> str:
        """Return the LLM-facing tool name for `h` (`h.model_name` or dotted ID with `_`)."""
        return h.model_name or h.id.replace(".", "_")

    def register(self, h: Handler) -> Handler:
        """Validate invariants and register `h` by ID and model tool name.

        Raises:
            ValueError: If `risk`, `read_only`, uniqueness, model name format,
                or agent-visible argument safety checks fail.
        """
        if h.risk not in VALID_RISKS:
            raise ValueError(f"invalid risk {h.risk!r} for handler {h.id!r}")
        if h.read_only and h.risk != "safe":
            raise ValueError(
                f"handler {h.id!r} cannot be read_only=True with risk={h.risk!r}"
            )
        if h.id in self._by_id:
            raise ValueError(f"duplicate handler id {h.id!r}")

        mname = self.model_name(h)
        if not MODEL_NAME_RE.match(mname):
            raise ValueError(
                f"invalid model tool name {mname!r} for handler {h.id!r}; "
                "must match [a-zA-Z0-9_-]{1,64}"
            )
        if mname in self._by_model_name:
            other = self._by_model_name[mname].id
            raise ValueError(
                f"model tool name collision {mname!r} between {h.id!r} and {other!r}"
            )

        if h.agent_visible:
            for arg_name, ann in _extract_handler_args(h):
                if _is_forbidden_agent_arg(arg_name, ann):
                    raise ValueError(
                        f"agent_visible handler {h.id!r} may not accept path/command/address "
                        f"argument {arg_name!r}; set agent_visible=False or pass an entity ID"
                    )

        if not h.description:
            h.description = inspect.getdoc(h.run) or ""

        self._by_id[h.id] = h
        self._by_model_name[mname] = h
        return h

    def handler(self, id: str, risk: str, **kw: Any) -> Callable[[Any], Any]:
        """Decorator registering an async function `fn(ctx, **args) -> Result`."""

        def wrap(
            fn: Callable[..., Awaitable[Result]],
        ) -> Callable[..., Awaitable[Result]]:
            self.register(
                Handler(
                    id=id,
                    risk=risk,
                    run=fn,
                    description=kw.pop("description", inspect.getdoc(fn) or ""),
                    **kw,
                )
            )
            return fn

        return wrap

    def get(self, tool_id: str) -> Handler | None:
        """Look up a handler by canonical `tool_id`, or `None` if unregistered."""
        return self._by_id.get(tool_id)

    def by_model_name(self, name: str) -> Handler | None:
        """Look up a handler by its LLM-facing `name`, or `None` if absent."""
        return self._by_model_name.get(name)

    def all(self) -> list[Handler]:
        """Return all registered handlers in insertion order."""
        return list(self._by_id.values())

    def for_profile(self, profile: str) -> list[Handler]:
        """Return all handlers permitted in `profile`."""
        return [h for h in self._by_id.values() if profile in h.profiles]

    def agent_tools_for_profile(self, profile: str) -> list[Handler]:
        """Return all `agent_visible` handlers permitted in `profile`."""
        return [
            h for h in self._by_id.values() if profile in h.profiles and h.agent_visible
        ]

    def apply_backend(self, backends: Any) -> list[str]:
        """Replace handlers whose `needs` adapter is missing with a friendly stub and hide from agent."""
        missing_handlers: list[str] = []
        logged_caps: set[str] = set()

        async def _unsupported(_ctx: Any, **_args: Any) -> Result:
            return Result.error_("That isn't supported on this desktop yet.")

        for h in self._by_id.values():
            missing = [need for need in h.needs if not backends.has(need)]
            if not missing:
                continue
            h.run = _unsupported
            h.agent_visible = False
            missing_handlers.append(h.id)
            for cap in missing:
                if cap not in logged_caps:
                    logged_caps.add(cap)
                    log.warning(
                        "capability_missing: adapter %r unavailable on desktop %r",
                        cap,
                        getattr(backends, "desktop", None),
                        extra={
                            "data": {
                                "event": "capability_missing",
                                "adapter": cap,
                                "desktop": getattr(backends, "desktop", None),
                            }
                        },
                    )
        return missing_handlers
