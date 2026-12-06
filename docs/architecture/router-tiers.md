# Router Tiers and Fall-Through

Derived from `src/vesper/router/composite.py`, `src/vesper/router/tier1.py`, `src/vesper/router/semantic.py`, `src/vesper/router/slots.py`, and `src/vesper/agent/langchain_backend.py`.

```mermaid
flowchart TD
    IN["User utterance (STT or typed)"] --> F1{"features.router?"}
    F1 -- "False" --> T3["Tier 3: LangChainBackend (local LLM + ask_user)"]
    F1 -- "True" --> T1["Tier 1: Tier1Router.route (normalize + compiled YAML regexes + guards)"]

    T1 --> T1S["Pre-resolve slots via SlotRegistry (built-in, EntityStore, live WindowManager)"]
    T1S --> T1M{"Unique winner (margin >= 3 literal chars)?"}
    T1M -- "Yes (Resolved)" --> DISP["Dispatcher.call(handler_id, args, turn)"]
    T1M -- "Yes (Ambiguous slot)" --> P1["Prompts.open(select, prompts.select_s)"]
    P1 -- "Picked" --> DISP
    P1 -- "Cancelled / timeout" --> CANC["Yield ANSWER: Cancelled (no LLM fall-through)"]

    T1M -- "No match / tie / Unresolved" --> F2{"features.semantic_router & index ready?"}
    F2 -- "No" --> T3
    F2 -- "Yes" --> T2["Tier 2: SemanticRouter.route (bge-small-en-v1.5 ONNX on embed_pool)"]

    T2 --> T2E["Filter: semantic=true, safe/reversible only, typed slots only, guards pass"]
    T2E --> T2B{"Top cosine score & margin >= 0.05?"}
    T2B -- "score >= router.accept (0.89)" --> DISP
    T2B -- "router.ask (0.79) <= score < accept" --> P2["Prompts.open(select, top-3 candidates)"]
    P2 -- "Picked" --> DISP
    P2 -- "Cancelled / timeout" --> CANC
    T2B -- "score < router.ask" --> T3

    T3 --> T3LOOP["create_agent (ToolErrorMiddleware, HITL ask_user, ModelCallLimit=8)"]
    T3LOOP -- "tool calls" --> DISP
    T3LOOP -- "ask_user" --> HITL["Supervisor._ask -> resume(reply or TIMEOUT_NOTE)"]
    HITL --> T3LOOP
    T3LOOP -- "final text / fallback summary" --> ANS["EventType.ANSWER"]
    DISP --> ANS
```

## Calibration and safety boundaries

- **Tier 1 (`Tier1Router`):** Requires at least `MIN_LITERAL_MARGIN = 3` literal characters between the winning intent and runner-up after pre-resolving slots; closer ties fall through safely.
- **Tier 2 (`SemanticRouter`):** Strictly excludes `destructive` and `privileged` intents as well as intents with free-text or entity slots. Calibrated on `Xenova/bge-small-en-v1.5` (ADR 0006): `router.accept = 0.89`, `router.ask = 0.79`, `MIN_SCORE_MARGIN = 0.05`. Embeddings run on `embed_pool` (`max_workers=1`) with `ort_options()` and are cached in `vesper.db` (`intent_embeddings`).
- **Tier 3 (`LangChainBackend`):** Prepends `[<timestamp>]` to the user message, caps model calls at `MAX_MODEL_CALLS = 8`, rolls over sessions above `MAX_SESSION_TOKENS = 90_000` (`chars // 4`), and always resumes timed-out `ask_user` interrupts with `{"type": "respond", "message": TIMEOUT_NOTE}`.
