# Single Tool-Call Path

Derived from `src/vesper/router/composite.py`, `src/vesper/agent/adapters.py`, `src/vesper/handlers/dispatcher.py`, `src/vesper/handlers/registry.py`, `src/vesper/handlers/audit.py`, `src/vesper/handlers/undo.py`, and `src/vesper/prompts.py`.

Every tool invocation — whether matched deterministically by the router or requested by the LLM agent — passes through `Dispatcher.call()`. Nothing calls `Handler.run` directly.

```mermaid
flowchart TD
    R["CompositeBackend (Tier 1 / Tier 2 match)"] --> CALL["Dispatcher.call(tool_id, args, turn)"]
    A["LangChainBackend -> to_langchain() StructuredTool"] --> CALL

    CALL --> G1{"Registered & in turn.profile?"}
    G1 -- "No" --> REF["Refuse + AuditLog.write(refused=...)"]
    G1 -- "Yes" --> G2{"background profile?"}
    G2 -- "Yes & not (read_only and safe)" --> REF
    G2 -- "OK" --> G3{"risk == privileged?"}
    G3 -- "Yes" --> REF
    G3 -- "No" --> G4{"args_model Pydantic validation"}
    G4 -- "ValidationError" --> REF
    G4 -- "Valid" --> G5{"features.speaker_verify & risk == destructive?"}
    G5 -- "Unverified voice" --> REF
    G5 -- "OK / skipped" --> TO["asyncio.timeout(h.timeout_s) + ctx.bind_timeout"]

    TO --> G6{"risk == destructive OR (turn.saw_untrusted and risk != safe)?"}
    G6 -- "Yes" --> CONF["ctx.confirm() -> Prompts.open (pauses timeout clock)"]
    CONF -- "Denied / timeout" --> REF
    CONF -- "Confirmed" --> RUN["await h.run(ctx, **validated_args)"]
    G6 -- "No" --> RUN

    RUN --> UT{"h.untrusted_output?"}
    UT -- "Yes" --> FLAG["turn.saw_untrusted = True"]
    UT -- "No" --> UNDO
    FLAG --> UNDO{"record_undo & result.ok & result.inverse?"}

    UNDO -- "Yes" --> PUSH["UndoLog.push -> EventBus.emit(action_done)"]
    UNDO -- "No" --> AUD["AuditLog.write (skips unrefused read_only+safe)"]
    PUSH --> AUD
    AUD --> RET["Return Result (summary + for_model)"]
```

## Policy invariants verified in code

- **`read_only` != `safe`:** `Registry.register()` requires `read_only=True` handlers to have `risk == "safe"`, but `safe` handlers may mutate state (`read_only=False`, e.g. `volume.set`). The `background` profile permits only handlers that are **both** `read_only=True` and `risk == "safe"`.
- **Untrusted-output rule:** Handlers such as `windows.list` and `clipboard.read` set `untrusted_output=True`. Once one runs in a turn, `turn.saw_untrusted` becomes `True`, forcing confirmation for any subsequent non-`safe` handler in that turn.
- **Undo replay:** `UndoLog.last()` replays the stored `Inverse` back through `Dispatcher.call(..., record_undo=False)` so undo itself is validated, timed, and audited without pushing a nested undo entry.
- **No handler can crash the daemon:** `TimeoutError`, `PromptAborted`, and any `Exception` inside `h.run()` are converted into `Result.error_(...)`.
