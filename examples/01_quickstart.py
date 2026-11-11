"""Quickstart: put a guard in front of an agent's tools, with no data.

A support agent can refund orders. The policy says: refunds need the user's explicit yes, and refunds above
$100 are not allowed. The guard repairs instead of only blocking: it asks for confirmation, or returns the broken
rule, and the call runs once the policy holds.

Run:  python examples/01_quickstart.py
"""
from causalrepair import Guard, Policy, ToolCall, argument_bounds, require_confirmation

orders = {42: {"paid": 60.0, "refunded": 0.0}}


def refund(order_id: int, amount: float) -> str:
    orders[order_id]["refunded"] += amount
    return f"refunded ${amount:.2f} on order {order_id}"


policy = Policy(guarded={"refund"})                       # only state-changing tools are reviewed
policy.add(require_confirmation())                        # an explicit "yes" before any guarded call
policy.add(argument_bounds("refund", "amount", high=100))


@policy.rule(tools={"refund"}, category="eligibility")
def not_more_than_paid(call, trace):
    o = orders.get(call.args["order_id"])
    if o is None:
        return "no such order."
    if o["refunded"] + call.args["amount"] > o["paid"]:
        return f"the refund would exceed the ${o['paid']:.2f} paid."


guard = Guard(policy, mode="nearest")                      # the nearest repair: needs no data
session = guard.session()
tools = session.tools({"refund": refund})                 # every call now passes the guard

session.user("Hi, please refund order 42, it arrived broken.")
print(tools["refund"](order_id=42, amount=60.0))          # -> asks the agent to get an explicit yes
session.user("Yes, go ahead.")
print(tools["refund"](order_id=42, amount=80.0))          # -> rule feedback: more than was paid
print(tools["refund"](order_id=42, amount=60.0))          # -> runs

for r in session.records:
    print(f"{r['tool']:7s} {str(r['args']):35s} -> {r['chosen']:13s} stratum={r['stratum']}")
