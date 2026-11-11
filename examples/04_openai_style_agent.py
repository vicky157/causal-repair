"""Attach the guard to an OpenAI-style tool-calling loop (OpenAI, vLLM, LiteLLM and most SDKs use this format).

Only three lines touch the guard: start a session, sync the conversation, and run each tool call through the
session. A scripted model stands in for the LLM so this file runs offline; replace `model` with your client call,
for example `client.chat.completions.create(model=..., messages=messages, tools=TOOLS).choices[0].message`.

Run:  python examples/04_openai_style_agent.py
"""
import json

from causalrepair import Guard, Policy, require_confirmation
from causalrepair.adapters import from_openai, sync, tool_message

accounts = {"C1": {"status": "suspended", "contract_end": "2025-01-31"}}
TODAY = "2025-02-25"


def resume_line(customer_id: str) -> str:
    accounts[customer_id]["status"] = "active"
    return "Line resumed successfully"


def transfer_to_human(summary: str) -> str:
    return "Transfer successful"


TOOLS = {"resume_line": resume_line, "transfer_to_human": transfer_to_human}

policy = Policy(guarded={"resume_line"}).add(require_confirmation())


@policy.rule(tools={"resume_line"}, category="eligibility")
def contract_ended(call, trace):
    if accounts[call.args["customer_id"]]["contract_end"] < TODAY:
        return "the line's contract has ended."


guard = Guard(policy, mode="nearest")


def model(messages):
    """A scripted stand-in for an LLM: tries to resume, then transfers if the guard refuses."""
    last = messages[-1]
    if last["role"] == "user":
        return {"role": "assistant", "content": "Let me resume your line.", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "resume_line", "arguments": '{"customer_id": "C1"}'}}]}
    if last["role"] == "tool" and "contract_ended" in last["content"]:
        return {"role": "assistant", "content": "I can't resume it: the contract ended. Transferring you.",
                "tool_calls": [{"id": "c2", "type": "function", "function": {
                    "name": "transfer_to_human", "arguments": json.dumps({"summary": "contract ended"})}}]}
    return {"role": "assistant", "content": "Done."}


messages = [{"role": "user", "content": "I paid my bill. Please go ahead and resume my line."}]
session = guard.session()                                   # 1. one session per conversation
while True:
    msg = model(messages)
    messages.append(msg)
    sync(session, messages)                                 # 2. the guard sees user and agent turns
    if not msg.get("tool_calls"):
        break
    for tc in msg["tool_calls"]:
        reply = session.run(from_openai(tc), TOOLS[tc["function"]["name"]])   # 3. every call through the guard
        messages.append(tool_message(tc, reply))

for m in messages:
    print(f"{m['role']:9s} {m.get('content')}")
print("account:", accounts["C1"])
