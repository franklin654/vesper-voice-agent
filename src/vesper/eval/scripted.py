"""Scripted `BaseChatModel` for deterministic agent/HITL/session eval cases.

Layer:
    Eval / Test Double. Feeds scripted `ask:`, `tool:`, `bad_args`, or `say:`
    responses from `case.context.model_script` into `LangChainBackend` so
    mechanics cases run without a live `llama-server`.

Boundaries:
    - Eval/test double only; never used in `vesperd`.

Feature flags:
    - None.

Concurrency:
    - Implements async `_agenerate` and `_astream` for `LangChainBackend`.

Invariants:
    - Records every seen message list in `seen_messages` and increments
      `calls`; replies `"ok"` once the script is exhausted so cases always
      terminate.

Failure modes:
    - Malformed `tool:<name>:<json>` tokens raise `json.JSONDecodeError`.

Side effects:
    - None.

References:
    - Phase 1 Step 7 Guide v1.2, `make eval-mechanics`.
"""

import json

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult


def _call(name: str, args: dict, n: int) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args, "id": f"s{n}", "type": "tool_call"}],
    )


def parse(token: str, n: int) -> AIMessage:
    """Convert one scripted token (`ask:`, `tool:`, `bad_args`, or `say:`) into an `AIMessage`."""
    if token == "bad_args":
        return _call("add", {"a": "not a number", "b": None}, n)
    if token.startswith("ask:"):
        return _call("ask_user", {"question": token[4:]}, n)
    if token.startswith("tool:"):
        _, name, args = token.split(":", 2)
        return _call(name, json.loads(args or "{}"), n)
    return AIMessage(content=token.removeprefix("say:"))


from pydantic import Field


class ScriptedModel(BaseChatModel):
    """Deterministic `BaseChatModel` replaying `script` tokens across model calls."""

    script: list = Field(default_factory=list)
    calls: int = 0
    seen_messages: list = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kw):
        """Return `self` unchanged so `create_agent` binds tools without network calls."""
        return self

    def last_input_text(self) -> str:
        """Return the concatenated text of the most recent model input message batch."""
        if not self.seen_messages:
            return ""
        parts = []
        for m in self.seen_messages[-1]:
            content = getattr(m, "content", "")
            parts.append(content if isinstance(content, str) else str(content))
        return "\n".join(parts)

    def _next(self) -> AIMessage:
        n = self.calls
        self.calls += 1
        return (
            parse(str(self.script[n]), n)
            if n < len(self.script)
            else AIMessage(content="ok")
        )

    def _generate(self, messages, stop=None, run_manager=None, **kw):
        self.seen_messages.append(list(messages))
        return ChatResult(generations=[ChatGeneration(message=self._next())])

    async def _agenerate(self, messages, stop=None, run_manager=None, **kw):
        return self._generate(messages)

    async def _astream(self, messages, stop=None, run_manager=None, **kw):
        self.seen_messages.append(list(messages))
        msg = self._next()
        if msg.tool_calls:
            chunks = [
                {
                    "name": c["name"],
                    "args": json.dumps(c["args"]),
                    "id": c["id"],
                    "index": i,
                }
                for i, c in enumerate(msg.tool_calls)
            ]
            yield ChatGenerationChunk(
                message=AIMessageChunk(content="", tool_call_chunks=chunks)
            )
        else:
            yield ChatGenerationChunk(message=AIMessageChunk(content=msg.content))
