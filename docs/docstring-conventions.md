# Docstring Conventions

This document defines the code-level documentation standard for `src/vesper`. It is enforced by `ruff` (`select = ["D"]`, Google convention, `D417` ignored), `interrogate`, and `mkdocs build --strict` via `make docs-check`.

## General rules

1. **Google style.** Follow the [Google Python Style Guide](https://google.github.io/styleguide/pyguide.html#38-comments-and-docstrings).
2. **Do not repeat types.** Type annotations live in function and attribute signatures; never duplicate them inside `Args:`, `Returns:`, or `Yields:`.
3. **Partial `Args:` sections are allowed.** `D417` is intentionally ignored. Only document parameters whose meaning, units, config source, or constraints are not obvious from the signature.
4. **British spelling.** Match the project's design docs and ADRs (for example *behaviour*, *normalise*, *serialise*, *cancelled*, *authorisation*).
5. **Accuracy over volume.** Do not restate the code line by line. Document contracts, invariants, units, config keys, side effects, and failure modes.
6. **Code is truth.** Never document Phase 3+ planned features (such as MCP host, ADK backend, web client, or cloud scheduler) as if they are implemented; mention them only where an explicit stub or reserved field exists in the code.

## Model-facing and wire-schema docstrings (do not edit)

Some docstrings in `src/vesper` are **runtime data**, not developer documentation:

- **`@handler` / `Registry.register` functions:** `Registry` reads `inspect.getdoc(fn)` as `Handler.description`, which is sent verbatim to the local LLM as the tool description via `to_langchain`.
- **`ask_user` (`src/vesper/agent/hitl.py`):** Its docstring directly shapes tool-calling behaviour on a quantised local model.
- **Pydantic `args_model` classes and `protocol.py` models (`Event`, `Command`, `State`, `EventType`, `CommandType`):** Pydantic exports class docstrings into JSON Schema `description` fields (affecting LLM tool schemas and `docs/protocol.schema.json`).
- **System prompts and intent YAML (`prompts.py`, `intents/*.yaml`):** Runtime prompt/routing data.

For these objects:

- **Never add or edit their docstrings** during documentation-only work.
- Place developer notes in the **module docstring** or `#` comments instead.
- If a model-facing handler function has no docstring, suppress `D103` inline rather than adding a docstring:

```python
async def _my_handler(ctx: HandlerContext) -> Result:  # noqa: D103  # model-facing: see docs/docstring-conventions.md
    ...
```

All model-facing descriptions, argument JSON schemas, `ask_user`, and the exported protocol JSON schema are guarded by `tests/test_tool_descriptions_snapshot.py`.

## Module docstrings

Every module under `src/vesper/` must have a module docstring covering the items below (omit a bullet only when genuinely not applicable, or state "None" for clarity where helpful):

- **Role and layer:** What the module owns and which architectural layer it belongs to.
- **Must not do:** Explicit boundaries (for example, "never imports framework types", "never calls a handler's `run` directly").
- **Feature flag:** The `[features]` key that gates this module, if any.
- **Async / thread ownership:** Which thread or executor runs what (`MicThread`, the 1-thread wake-word executor, the `asyncio` event loop, background worker threads).
- **Invariants:** Guarantees the module relies on or maintains.
- **Failure modes:** What can fail and how `Supervisor` or callers recover.
- **Side effects:** D-Bus calls, filesystem I/O, SQLite writes, network sockets, or subprocesses.
- **References:** Relevant ADR(s) or Design / Guide sections.

### Example module docstring

```python
"""Wire protocol models and event constructors for Vesper's local API.

Layer: Core / Protocol (shared by the daemon, event bus, supervisor, router,
agent backend, and thin clients).

Boundaries:
    - Pure data definitions and factory helpers only; must not import I/O,
      FastAPI, LangChain, Qt, or desktop backend modules.
    - Class docstrings on `Event`, `Command`, `State`, `EventType`, and
      `CommandType` are intentionally omitted because Pydantic exports class
      docstrings into `docs/protocol.schema.json`.

Feature flags:
    - None for the module itself. `State.CONVERSATION` is reserved and never
      entered unless `features.conversation` is enabled.

Concurrency:
    - Immutable value types and stateless factory functions; safe to construct
      on the daemon's single `asyncio` event loop.

Invariants:
    - `Event.seq` defaults to `0` and is assigned monotonically by `EventBus.emit`.
    - Adding new `EventType` or `CommandType` members or optional fields is
      backwards-compatible; renaming or removing members requires bumping
      `PROTOCOL_VERSION` and regenerating `docs/protocol.schema.json`.

Failure modes:
    - Invalid payloads raise `pydantic.ValidationError` at the WebSocket
      boundary in `vesper.api`, which emits an `EventType.ERROR` frame rather
      than crashing the daemon.

Side effects:
    - None.

References:
    - Design v2.0.6 (Protocol & Local API), Phase 2 Guide v2.0.6 (§1).
"""
```

## Public classes, methods, and functions

- Start with a concise one-line imperative summary.
- Add only what the signature cannot express:
  - **Units** (`ms` vs `s`, bytes, percent).
  - **Config keys** that supply defaults or thresholds (for example `timeouts.turn_s`).
  - **`Raises:`** for documented exception contracts.
  - **Risk class and undo behaviour** for handlers (in module docs or comments when the handler docstring is model-facing).
  - **Call-path restrictions**, such as *"Never call directly; go through `Dispatcher.call()`."*
- **Private helpers** (`_name`) need a docstring only when the logic is non-obvious.
- **Protocols and ABCs** (`agent/backend.py`, `backends/base.py`, `handlers/registry.py`) receive the fullest documentation: the interface contract, guarantees every implementer must uphold, and a short usage or implementation example.

### Example class / method docstring

```python
class AgentBackend(Protocol):
    """Text-in, protocol-events-out boundary between the daemon and any agent.

    Implementations receive plain text (never audio frames or STT streams) and
    yield `Event` instances on the daemon's `asyncio` event loop. The daemon
    and `Supervisor` never inspect framework-specific types behind this
    protocol.

    Implementer guarantees:
        - Async-only: never block the event loop with synchronous model calls.
        - One active turn per thread/session: refuse a new `run()` while an
          interrupt (`pending_question`) is still open.
        - Timeouts and restart recovery pass `reply=None` to `resume()`, which
          must still resolve the paused turn cleanly rather than leaving the
          checkpoint parked.
    """

    def run(
        self,
        turn_id: str,
        user_text: str,
        *,
        session_id: str | None = None,
        turn: Any = None,
    ) -> AsyncIterator[Event]:
        """Start a new turn and stream protocol events until completion or pause.

        Args:
            turn_id: Unique identifier for the current turn.
            user_text: Plain-text utterance (from STT or typed input).
            session_id: Conversation thread identifier; defaults to
                `turn.session_id` or `turn_id` when omitted.
            turn: Optional `Turn` context carrying trace marks, source, and
                audio metadata for downstream handlers.

        Yields:
            Protocol `Event` objects (`TOKEN`, `TOOL_STARTED`, `TOOL_FINISHED`,
            `ASK_USER`, `ANSWER`, or `ERROR`).

        Raises:
            RuntimeError: If a previous question is still pending on the same
                thread/session.
        """
        ...
```

## Static analysis guarantee

`mkdocstrings-python` is configured in `mkdocs.yml` with:

- `paths: [src]`
- `allow_inspection: false`
- `force_inspection: false`

Documentation builds use Griffe's static AST analyser exclusively. Building the site never imports `PySide6`, never loads ONNX or whisper models, and never opens audio devices or D-Bus connections.
