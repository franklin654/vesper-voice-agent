"""Routing outcome value object (`RouteDecision`) shared across router tiers.

Layer:
    Router / Data Model. Represents the result of Tier-1 grammar matching,
    Tier-2 semantic matching, user cancellation, or fall-through to Tier 3.

Boundaries:
    - Pure dataclass; no I/O or runtime dependencies.

Feature flags:
    - None.

Concurrency:
    - Created per turn on the `asyncio` event loop.

Invariants:
    - `tier` is `0` (agent fall-through), `1` (exact grammar), or `2`
      (semantic).

Failure modes:
    - None.

Side effects:
    - None.

References:
    - Phase 2 Guide v2.0.6 (§3, §9).
"""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class RouteDecision:
    """Outcome produced by `Tier1Router` or `SemanticRouter` for a single turn."""

    tier: int  # 0 = agent fall-through, 1 = exact grammar, 2 = semantic
    intent: str | None = None
    handler_id: str | None = None
    confidence: float = 0.0
    slots: dict[str, Any] = field(default_factory=dict)
    args: dict[str, Any] = field(default_factory=dict)
    cancelled: bool = False
    cancel_reason: str = ""

    @property
    def route_name(self) -> str:
        """Return human-readable tier label: `"exact"`, `"semantic"`, or `"agent"`."""
        if self.tier == 1:
            return "exact"
        if self.tier == 2:
            return "semantic"
        return "agent"

    @staticmethod
    def agent() -> "RouteDecision":
        """Construct a fall-through decision (`tier=0`) delegating to the LLM agent."""
        return RouteDecision(tier=0)
