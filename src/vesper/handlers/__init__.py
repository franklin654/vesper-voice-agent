"""Tool handler registry, dispatcher, audit/undo logs, and domain handlers.

Layer:
    Handlers. Owns the single `Registry` shared by the deterministic router
    and the LLM agent, the `Dispatcher` execution gate, `AuditLog`, `UndoLog`,
    safe subprocess execution (`proc`), and all domain handlers (`system/`,
    `windows`, `files`, `reminders`, `session`, `placeholders`).

Boundaries:
    - Nothing calls a handler's `run` directly; every tool call goes through
      `Dispatcher.call()`.
    - Model-facing docstrings on `@handler` functions and Pydantic `args_model`
      classes are runtime prompts/schemas and must not be edited casually.

Feature flags:
    - Subsets of handlers are gated by `features.system_handlers`,
      `features.windows`, `features.files`, `features.scheduler`, and
      `features.command_session`.

Concurrency:
    - Async handlers run on the daemon's single `asyncio` event loop under
      `Dispatcher`'s per-handler `asyncio.timeout(h.timeout_s)`.

Invariants:
    - `read_only` is distinct from `safe`; the `background` profile permits
      only handlers with both `read_only=True` and `risk == "safe"`.

Failure modes:
    - Handler exceptions, timeouts, and prompt cancellations are caught by
      `Dispatcher.call()` and returned as `Result.error_(...)`.

Side effects:
    - Delegates desktop/OS side effects to `vesper.backends` and persistence
      to `vesper.db`.

References:
    - Design v2.0.6 (Single tool-call path & Risk classes), Phase 2 Guide
      v2.0.6 (§1, §3, §5–§8).
"""
