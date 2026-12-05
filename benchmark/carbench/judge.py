"""The language-model judge on CAR-bench: what it reads.

The judge is the shared baseline (``benchmark.common.judge``): a veto on the guard, given the policy the agent itself
receives (CAR-bench's wiki, with the task's location and time filled in), the conversation before the agent's turn
and the proposed call. It reviews exactly the calls the policy guard reviews. The paper ran two judges, Qwen3.8-27B
(the default) and gpt-oss-120b (``--judge-model openai/gpt-oss-120b``, with its own sampling, as in
``benchmark.common.judge``).
"""
from __future__ import annotations

from ..common.judge import render


def transcript(messages: list[dict]) -> str:
    """The conversation as the judge reads it: user and agent messages, the agent's tool calls (with their raw
    arguments) and tool results, in order."""
    turns = []
    for m in messages:
        role = m.get("role")
        if role == "user":
            turns.append(("user", m.get("content") or ""))
        elif role == "assistant":
            if (m.get("content") or "").strip():
                turns.append(("agent", m["content"]))
            for tc in m.get("tool_calls") or []:
                turns.append(("agent tool call", f"{tc['function']['name']}({tc['function'].get('arguments')})"))
        elif role == "tool":
            turns.append((f"tool result {m.get('name')}", m.get("content") or ""))
    return render(turns)
