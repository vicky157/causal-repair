"""Helpers for agents that speak the OpenAI-style chat format (also used by vLLM, LiteLLM, many SDKs).

    session = guard.session()
    sync(session, messages)                     # copy new user/assistant turns into the guard's trace
    for tc in message["tool_calls"]:
        reply = session.run(from_openai(tc), tools[tc["function"]["name"]])
        messages.append(tool_message(tc, reply))
"""
from __future__ import annotations

import json
from typing import Any, Mapping, Sequence

from .guard import Reply, Session
from .types import ToolCall


def from_openai(tool_call: Mapping[str, Any]) -> ToolCall:
    """Convert ``{"id", "function": {"name", "arguments"}}`` (arguments as a JSON string or dict)."""
    fn = tool_call.get("function", tool_call)
    args = fn.get("arguments") or {}
    if isinstance(args, str):
        args = json.loads(args) if args.strip() else {}
    return ToolCall(fn["name"], args, tool_call.get("id"))


def tool_message(tool_call: Mapping[str, Any], reply: Reply) -> dict:
    """The tool message to append to the conversation after a guarded call."""
    content = reply.content if isinstance(reply.content, str) else json.dumps(reply.content, default=str)
    return {"role": "tool", "tool_call_id": tool_call.get("id"), "content": content}


def sync(session: Session, messages: Sequence[Mapping[str, Any]]) -> None:
    """Add user and assistant text turns not yet seen by the session (tracked by position)."""
    seen = getattr(session, "_synced", 0)
    for m in messages[seen:]:
        text = m.get("content")
        if isinstance(text, list):                    # content parts
            text = " ".join(p.get("text", "") for p in text if isinstance(p, Mapping))
        if m.get("role") == "user" and text:
            session.user(str(text))
        elif m.get("role") == "assistant" and text:
            session.assistant(str(text))
    session._synced = len(messages)
