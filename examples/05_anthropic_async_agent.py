"""Attach the guard to an async agent that speaks the Anthropic Messages format (tool_use / tool_result blocks).

The tools are async functions, and a veto adds a check that is not part of the policy: a daily refund limit. A
scripted model stands in for the LLM so this file runs offline. It returns objects shaped like the SDK's, so the loop
is unchanged with a real client: replace `model(messages)` with
`await client.messages.create(model=..., max_tokens=1024, tools=TOOL_SCHEMAS, messages=messages)` from
`anthropic.AsyncAnthropic()`.

Run:  python examples/05_anthropic_async_agent.py
"""
import asyncio
from types import SimpleNamespace as Block

from causalrepair import Guard, Policy, Veto, require_confirmation
from causalrepair.adapters import from_anthropic, sync, text_of, tool_result, tool_uses

orders = {"A7": {"paid": 40.0, "refunded": 0.0}, "B2": {"paid": 300.0, "refunded": 0.0}}
DAILY_LIMIT = 100.0
refunded_today = 0.0


async def refund(order_id: str, amount: float) -> str:
    global refunded_today
    await asyncio.sleep(0)                                # a network call in a real system
    orders[order_id]["refunded"] += amount
    refunded_today += amount
    return f"refunded ${amount:.2f} on order {order_id}"


async def lookup_order(order_id: str) -> dict:
    return orders[order_id]


TOOLS = {"refund": refund, "lookup_order": lookup_order}

policy = Policy(guarded={"refund"}).add(require_confirmation())


@policy.rule(tools={"refund"}, category="eligibility")
def not_more_than_paid(call, trace):
    o = orders.get(call.args["order_id"])
    if o is None:
        return "no such order."
    if o["refunded"] + call.args["amount"] > o["paid"]:
        return f"the refund would exceed the ${o['paid']:.2f} paid."


def daily_limit(call, decision, session):
    """A veto: a check outside the policy. It can stop a call the guard would run, never run one it stopped."""
    if decision.allowed and refunded_today + decision.call.args["amount"] > DAILY_LIMIT:   # the call that would run
        return Veto(f"GUARD: not executed. This refund would pass the ${DAILY_LIMIT:.0f} daily limit. Tell the user "
                    "a colleague will follow up.", "daily_limit")


guard = Guard(policy, mode="nearest", vetoes=[daily_limit])


def model(messages):
    """A scripted stand-in for the LLM: asks for both refunds, then reports what happened."""
    if len(messages) == 1:
        return Block(content=[
            Block(type="text", text="I'll process both refunds."),
            Block(type="tool_use", id="t1", name="refund", input={"order_id": "A7", "amount": 40.0}),
            Block(type="tool_use", id="t2", name="refund", input={"order_id": "B2", "amount": 300.0})])
    return Block(content=[Block(type="text", text="Order A7 is refunded. Order B2 is over today's refund limit, so "
                                                  "a colleague will follow up with you.")])


async def main():
    messages = [{"role": "user", "content": "Please refund order A7 ($40) and order B2 ($300). Yes, go ahead."}]
    session = guard.session()                                          # 1. one session per conversation
    while True:
        response = model(messages)
        messages.append({"role": "assistant", "content": response.content})
        sync(session, messages)                                        # 2. the guard sees the text turns
        uses = tool_uses(response)
        if not uses:
            break
        results = []
        for block in uses:                                             # 3. every call through the guard
            call = from_anthropic(block)
            reply = await session.arun(call, TOOLS[call.name])
            results.append(tool_result(block, reply))
        messages.append({"role": "user", "content": results})

    for m in messages:
        blocks = m["content"] if isinstance(m["content"], list) else [m["content"]]
        for b in blocks:
            if getattr(b, "type", None) == "tool_use":
                print(f"{m['role']:9s} tool_use {b.name}({b.input})")
            elif isinstance(b, dict) and b.get("type") == "tool_result":
                print(f"{m['role']:9s} tool_result {b['content']}")
            else:
                print(f"{m['role']:9s} {text_of([b])}")
    print("decisions:", [(r["args"]["order_id"], r["chosen"]) for r in session.records])
    print("orders:", orders)


asyncio.run(main())
