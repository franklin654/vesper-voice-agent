"""Deterministic Tier-1 grammar router, Tier-2 semantic router, and `CompositeBackend`.

Layer:
    Router (Tiers 1 & 2). Intercepts high-confidence spoken or typed commands
    before invoking the Tier-3 LLM agent, routing matched intents through
    `Dispatcher.call()` via `CompositeBackend`.

Boundaries:
    - Never invokes `Handler.run` directly; `CompositeBackend` executes every
      matched handler through `Dispatcher.call()`.
    - Intent YAML files (`intents/*.yaml`) are runtime routing data; do not
      hard-code intent phrases in Python.

Feature flags:
    - Gated by `features.router` (Tier 1) and `features.semantic_router`
      (Tier 2).

Concurrency:
    - Async routing on the daemon's `asyncio` event loop; Tier-2 ONNX
      embedding runs on the dedicated 1-thread `embed_pool` executor.

Invariants:
    - Ambiguous ties or unresolved slots always fall through safely to Tier 3
      (`RouteDecision.agent()`), never guessing an action.

Failure modes:
    - Startup YAML typos or mismatched risks fail fast via
      `validate_intents()`; runtime prompt cancellations return a cancelled
      `RouteDecision`.

Side effects:
    - Emits `ROUTE_DECISION` events, reads/writes `intent_embeddings` cache
      in `vesper.db`, and delegates handler side effects to `Dispatcher`.

References:
    - Design v2.0.6 (Router), Phase 2 Guide v2.0.6 (§1, §3, §9), ADR 0006.
"""
