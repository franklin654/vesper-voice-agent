"""LLM agent backend package (`AgentBackend`, LangChain runtime, HITL, and tool adapters).

Layer:
    Agent (Tier 3). Provides the framework-agnostic `AgentBackend` protocol,
    the `LangChainBackend` implementation using LangChain `create_agent` and
    `AsyncSqliteSaver`, human-in-the-loop (`ask_user`) middleware helpers,
    tool-error isolation middleware, and `Dispatcher`-backed tool adapters.

Boundaries:
    - Text-in, protocol-events-out only; audio and STT never enter this
      package.
    - All tool invocations from the model pass through `Dispatcher.call()` via
      `vesper.agent.adapters.to_langchain` rather than calling handlers
      directly.

Feature flags:
    - None; Tier-3 agent execution is always available as the fallback tier.

Concurrency:
    - Async-only (`astream`, `ainvoke`, `aget_state`) on the daemon's single
      `asyncio` event loop.

Invariants:
    - See `vesper.agent.backend`, `vesper.agent.hitl`, and
      `vesper.agent.langchain_backend`.

Failure modes:
    - Recoverable LLM transport errors yield `EventType.ERROR`; tool
      exceptions are converted to error `ToolMessage` results by
      `ToolErrorMiddleware`.

Side effects:
    - HTTP requests to the configured OpenAI-compatible LLM endpoint and
      SQLite checkpoint writes via `AsyncSqliteSaver`.

References:
    - Design v2.0.6 (`AgentBackend`), Phase 1 Step 7 Guide v1.2, ADR 0001.
"""
