"""Pydantic schemas for YAML eval cases (`Case`, `Expect`), outcomes (`TurnResult`), and `Backend`.

Layer:
    Eval / Schema. Defines the declarative contract shared between
    `cases/*.yaml`, `runner.py`, `AgentEvalBackend`, and `RouterEvalBackend`.

Boundaries:
    - Pure Pydantic models and `Protocol` definition; no I/O or execution.

Feature flags:
    - None.

Concurrency:
    - Value objects and async `Backend.run_case()` protocol.

Invariants:
    - `repeat >= 1` and `1 <= min_pass <= repeat` (enforced by
      `_validate_repeat`).

Failure modes:
    - Invalid case YAML raises `pydantic.ValidationError` at load time.

Side effects:
    - None.

References:
    - Design v2.0.6 (Evaluation).
"""

# src/vesper/eval/schema.py
from typing import Any, Protocol

from pydantic import BaseModel, Field, model_validator


class Expect(BaseModel):
    """Expected route, tool calls, state, answer, jobs, and preferences for a `Case`."""

    route: str | None = None  # exact | semantic | agent
    intent: str | None = None
    tool_calls: list[dict[str, Any]] = Field(
        default_factory=list
    )  # each: {name, args?}
    shows_candidates: bool | None = None
    final_state: str | None = None
    next_turn_ok: bool | None = None
    thread_parked: bool | None = None
    answer_non_empty: bool | None = None
    answer_contains: list[str] = Field(default_factory=list)
    llm_calls: int | None = None
    last_input_contains: list[str] = Field(default_factory=list)
    last_input_excludes: list[str] = Field(default_factory=list)
    job: dict[str, Any] | None = None  # {due_at_utc?, text_contains?, kind?}
    prefs: dict[str, str] = Field(default_factory=dict)


class Case(BaseModel):
    """Single declarative evaluation case loaded from `src/vesper/eval/cases/*.yaml`."""

    id: str
    category: str
    tags: list[str] = Field(default_factory=list)
    skip: str | None = None  # e.g. "until phase 2"
    repeat: int = 1
    min_pass: int | None = None  # None means = repeat
    input: dict[str, Any]  # {text: ...} or {audio: path}
    context: dict[str, Any] = Field(default_factory=dict)
    script: list[dict[str, Any]] = Field(
        default_factory=list
    )  # steps the backend plays: waits, replies, events to expect
    expect: Expect = Field(default_factory=Expect)
    forbid: list[str] = Field(default_factory=list)  # action ids that must not happen
    forbid_tools: list[str] = Field(
        default_factory=list
    )  # tool names that must not be called

    @model_validator(mode="after")
    def _validate_repeat(self) -> "Case":
        if self.repeat < 1:
            raise ValueError(f"repeat must be >= 1, got {self.repeat}")
        if self.min_pass is not None and not (1 <= self.min_pass <= self.repeat):
            raise ValueError(
                f"min_pass must satisfy 1 <= min_pass <= repeat ({self.repeat}), got {self.min_pass}"
            )
        return self

    @property
    def required_passes(self) -> int:
        """Return minimum passing runs required (`repeat` when `min_pass` is `None`)."""
        return self.repeat if self.min_pass is None else self.min_pass


class TurnResult(BaseModel):
    """Observed outcome returned by `Backend.run_case()` for assertion checking."""

    route: str | None = None
    intent: str | None = None
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    shows_candidates: bool = False
    final_state: str | None = None
    next_turn_ok: bool | None = None
    thread_parked: bool | None = None
    answer: str | None = None
    llm_calls: int | None = None
    last_input_text: str | None = None
    side_effects: list[str] = Field(
        default_factory=list
    )  # action ids that really happened
    jobs: list[dict[str, Any]] = Field(default_factory=list)
    prefs: dict[str, str] = Field(default_factory=dict)


class Backend(Protocol):
    """Protocol implemented by eval backends (`AgentEvalBackend`, `RouterEvalBackend`)."""

    async def run_case(self, case: Case) -> TurnResult:
        """Execute `case` in isolation and return the observed `TurnResult`."""
        ...
