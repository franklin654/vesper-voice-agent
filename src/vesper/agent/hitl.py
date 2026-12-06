"""Human-in-the-loop (`ask_user`) interrupt tool and resume helpers.

Layer:
    Agent / HITL. Defines the `ask_user` LangChain tool, the
    `HumanInTheLoopMiddleware` factory that intercepts it before execution,
    interrupt payload parsing, and `respond`-decision construction.

Boundaries:
    - `ask_user`'s docstring is **model-facing** and shapes tool-calling
      behaviour on quantised local models; never edit it during documentation
      work (guarded by `tests/test_tool_descriptions_snapshot.py`).
    - Must not import daemon, audio, or desktop backend modules.

Feature flags:
    - None; always active in `LangChainBackend`.

Concurrency:
    - Stateless synchronous helpers called from the async agent graph on the
      daemon's `asyncio` event loop.

Invariants:
    - `ask_user` raises `RuntimeError` if its body is ever executed, because
      `HumanInTheLoopMiddleware(interrupt_on={"ask_user": True})` intercepts
      every call.
    - `ACTION_REQUESTS` is the single constant for the LangChain interrupt
      payload key (`"action_requests"`).
    - `respond_decision()` always uses `{"type": "respond", ...}` (never
      `"reject"`, which marks the tool call as an error) and substitutes
      `TIMEOUT_NOTE` when `reply is None` so threads are never left parked.

Failure modes:
    - `parse_interrupt()` raises `KeyError` or `IndexError` if LangChain's
      interrupt payload shape changes unexpectedly.

Side effects:
    - None.

References:
    - Phase 1 Step 7 Guide v1.2, ADR 0001 (Addendum).
"""

from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain_core.tools import tool
from pydantic import BaseModel

ACTION_REQUESTS = (
    "action_requests"  # the one place the payload key is defined (v1's keyError)
)
TIMEOUT_NOTE = (
    "The user did not answer. Do not call ask_user again. "
    "Continue without that detail if you can; otherwise stop and say what is missing."
)


@tool
def ask_user(question: str) -> str:
    """Ask the user one short, specific question. This is the only way to ask the user anything.
    Use only when a required detail is missing and cannot be reasonably inferred or defaulted."""  # noqa: D205, D209  # model-facing: see docs/docstring-conventions.md
    raise RuntimeError("never executed: the middleware intercepts ask_user")


def hitl_middleware() -> HumanInTheLoopMiddleware:
    """Create the `HumanInTheLoopMiddleware` configured to interrupt on `ask_user`."""
    return HumanInTheLoopMiddleware(interrupt_on={"ask_user": True})


class PendingQuestion(BaseModel):
    """Parsed question text extracted from a paused `ask_user` interrupt."""

    text: str
    tool_call_id: str | None = None


def parse_interrupt(value: dict) -> PendingQuestion:
    """Extract the pending `ask_user` question from a LangGraph `Interrupt.value`.

    Verified against LangChain 1.5.2 payload shape:
    `{"action_requests": [{"name", "args", "description"}], "review_configs": [...]}`.
    """
    request = value[ACTION_REQUESTS][0]
    return PendingQuestion(text=request["args"]["question"])


def respond_decision(reply: str | None) -> dict:
    """Build a LangChain HITL `respond` decision for resuming `ask_user`.

    Uses `{"type": "respond", ...}` so the text returns as a normal tool
    result rather than an error. When `reply` is `None` (timeout or start-up
    recovery), substitutes `TIMEOUT_NOTE`.
    """
    return {"type": "respond", "message": reply if reply is not None else TIMEOUT_NOTE}
