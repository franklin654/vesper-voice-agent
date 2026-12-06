"""Deterministic and live evaluation harness for Vesper (`python -m vesper.eval`).

Layer:
    Eval / Verification. Runs YAML suites (`cases/*.yaml`) against
    `RouterEvalBackend` (`--backend router`), `AgentEvalBackend` (`--backend
    langchain`, scripted or live `llama-server`), and `audio_eval`
    (`make eval-audio`).

Boundaries:
    - Test and evaluation harness only; never imported by `vesperd` at
      runtime.
    - All eval runs use temporary SQLite databases and fake desktop runners
      so they never mutate user files, settings, or live desktop state.

Feature flags:
    - Individual cases can override `[features]` via `case.context`.

Concurrency:
    - Async case execution via `asyncio.run()`; each case runs in an isolated
      temporary directory and closes all `aiosqlite` connections in `finally`.

Invariants:
    - `forbid` and `forbid_tools` are zero-tolerance across repeated runs
      (`repeat > 1`).

Failure modes:
    - CLI exits `1` if any case fails or errors, `0` otherwise.

Side effects:
    - Creates temporary directories/SQLite DBs (cleaned up after each case);
      live `--backend langchain` cases without `model_script` call `cfg.llm`.

References:
    - Design v2.0.6 (Evaluation), Phase 2 Guide v2.0.6 (§1, §3, §9, §10.5).
"""
