"""Helpers for the two common chat formats. Each accepts plain dicts or the official SDKs' objects.

OpenAI-style (OpenAI, vLLM, LiteLLM and many SDKs):

    sync(session, messages)                     # copy new user/assistant turns into the guard's trace
    for tc in message.tool_calls:
        reply = session.run(from_openai(tc), tools[tc.function.name])
        messages.append(tool_message(tc, reply))

Anthropic Messages (``tool_use`` and ``tool_result`` content blocks):

    sync(session, messages)
    results = [tool_result(b, session.run(from_anthropic(b), tools[b.name])) for b in tool_uses(response)]
    messages += [{"role": "assistant", "content": response.content}, {"role": "user", "content": results}]

``sync`` reads only text: tool results, which the Anthropic format sends in user turns, never count as something
the user said.
"""
from __future__ import annotations

import json
from typing import Any, Mapping, Sequence

from .guard import Reply, Session
from .types import ToolCall

TEXT_PARTS = ("text", "input_text", "output_text")


def _get(obj: Any, key: str, default: Any = None) -> Any:
    """A field of a dict or of an SDK object."""
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _content(content: Any) -> str:
    """A result as the text a chat message carries."""
    return content if isinstance(content, str) else json.dumps(content, default=str)


def text_of(content: Any) -> str:
    """The text of a message's content: a string, or the text parts of a list of content parts or blocks."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts = []
    for p in content:
        if isinstance(p, str):
            parts.append(p)
        elif _get(p, "type", "text") in TEXT_PARTS and _get(p, "text"):
            parts.append(str(_get(p, "text")))
    return " ".join(parts)


# --------------------------------------------------------------------------------------------- OpenAI-style

def from_openai(tool_call: Any) -> ToolCall:
    """Convert ``{"id", "function": {"name", "arguments"}}`` (arguments as a JSON string or dict)."""
    fn = _get(tool_call, "function") or tool_call
    args = _get(fn, "arguments") or {}
    if isinstance(args, str):
        args = json.loads(args) if args.strip() else {}
    return ToolCall(_get(fn, "name"), args, _get(tool_call, "id"))


def tool_message(tool_call: Any, reply: Reply) -> dict:
    """The tool message to append to the conversation after a guarded call."""
    return {"role": "tool", "tool_call_id": _get(tool_call, "id"), "content": _content(reply.content)}


# --------------------------------------------------------------------------------------------- Anthropic

def tool_uses(message: Any) -> list:
    """The ``tool_use`` blocks of an assistant message or a Messages API response."""
    content = _get(message, "content") or []
    return [] if isinstance(content, str) else [b for b in content if _get(b, "type") == "tool_use"]


def from_anthropic(block: Any) -> ToolCall:
    """Convert a ``tool_use`` block ``{"type": "tool_use", "id", "name", "input"}``."""
    if _get(block, "type", "tool_use") != "tool_use":
        raise ValueError(f"expected a tool_use block, got {_get(block, 'type')!r}")
    return ToolCall(_get(block, "name"), dict(_get(block, "input") or {}), _get(block, "id"))


def tool_result(block: Any, reply: Reply) -> dict:
    """The ``tool_result`` block that answers a guarded ``tool_use`` (send it in the next user turn). A failed or
    timed-out call is marked ``is_error``; a call the guard did not run carries the guard's message."""
    return {"type": "tool_result", "tool_use_id": _get(block, "id"), "content": _content(reply.content),
            "is_error": reply.status in ("error", "unknown")}


# --------------------------------------------------------------------------------------------- both

def sync(session: Session, messages: Sequence[Any]) -> None:
    """Add user and assistant text turns not yet seen by the session (tracked by position)."""
    seen = getattr(session, "_synced", 0)
    for m in messages[seen:]:
        role, text = _get(m, "role"), text_of(_get(m, "content"))
        if role == "user" and text:
            session.user(text)
        elif role == "assistant" and text:
            session.assistant(text)
    session._synced = len(messages)
