---
title: Home
nav_order: 1
description: "causalrepair: a guard for AI agents that use tools. It checks every tool call and repairs unsafe calls."
permalink: /
---

# causalrepair

**A safety guard for AI agents that use tools.**

**Paper:** [Policy-Constrained Causal Repair for Tool-Using Agents](https://arxiv.org/abs/2612.00565) (arXiv) ·
**Code:** [github.com/vicky157/causal-repair](https://github.com/vicky157/causal-repair)

<picture>
  <source media="(prefers-reduced-motion: reduce) and (prefers-color-scheme: dark)" srcset="figures/how-it-works-dark.svg">
  <source media="(prefers-reduced-motion: reduce)" srcset="figures/how-it-works-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="causal-repair-method-dark.gif">
  <img src="causal-repair-method.gif" alt="A tool call goes from the agent through policy checks, plan risk assessment and enforcement. The guard can request confirmation or run an allowed action and return its result.">
</picture>

The guard sits between a language agent and your tools. Every call passes through a policy you control.
If an action would violate a rule, the guard can correct an argument, ask for confirmation or return the
broken rule to the agent. Feed that response back as the tool result.

Start with the nearest allowed repair. To compare what happens after different repairs, use
[randomized logs](learn.md) or [certify a plan](certify.md) with a risk limit. The core runs locally
without a model server. See [results and limitations](evaluation.md) for examples of the trade-offs.

## Install

```bash
pip install git+https://github.com/vicky157/causal-repair.git
```

You need Python 3.10 or newer. The only other packages it needs are numpy and scipy.

## A first example

A shop agent can refund orders. We want two rules: the user must say "yes" first, and a refund may not be more
than the customer paid.

```python
from causalrepair import Guard, Policy, require_confirmation

orders = {42: {"paid": 60.0}}

def refund(order_id, amount):
    return f"refunded ${amount:.2f} on order {order_id}"

policy = Policy(guarded={"refund"})          # the guard checks every call to "refund"
policy.add(require_confirmation())           # rule 1: the user must say "yes" first

@policy.rule(tools={"refund"})
def not_more_than_paid(call, trace):         # rule 2: no refund above what was paid
    if call.args["amount"] > orders[call.args["order_id"]]["paid"]:
        return "the refund is more than the customer paid."

guard = Guard(policy)                        # the default mode needs no data
session = guard.session()                    # one session for each conversation
tools = session.tools({"refund": refund})    # wrapped tools: every call now passes the guard

session.user("Please refund order 42.")      # tell the guard what the user says
print(tools["refund"](order_id=42, amount=60))

session.user("Yes, go ahead.")
print(tools["refund"](order_id=42, amount=80))
print(tools["refund"](order_id=42, amount=60))
```

It prints:

```text
GUARD: not executed. Before calling refund, list the exact action details to the user and obtain an explicit 'yes'. Then you may call the tool again.
GUARD: not executed. The call violates policy:
- [not_more_than_paid] the refund is more than the customer paid.
refunded $60.00 on order 42
```

The first call did not run, because the user had not said "yes". The second call did not run, because $80 is more
than the $60 that was paid. The third call broke no rule, so it ran. In a real agent, you give each of these
answers back to the model as the tool's result.

## Where to go next

| I want to ... | Read |
|---|---|
| set up a guard step by step | [Get started](getting-started.md) |
| understand the main ideas and words | [How it works](concepts.md) |
| write my own rules | [Write a policy](policies.md) |
| connect my agent (OpenAI style, Anthropic, async) | [Connect your agent](connect.md) |
| choose how the guard decides | [Choose a mode](modes.md) |
| learn from data which repair is safest | [Learn from logs](learn.md) |
| test whether a learned guard improves on nearest | [Test a learned guard](trials.md) |
| prove a risk limit in a simulator | [Certified plans](certify.md) |
| add my own checks, options and messages | [More options](customize.md) |
| run the ready-made examples | [Examples](examples.md) |
| run the paper's benchmarks | [Run the benchmarks](benchmarks.md) |
| understand what the results cover | [Results and limitations](evaluation.md) |
| look up a class or function | [API reference](api.md) |
| fix a problem | [Questions and fixes](faq.md) |
| see how the repository is organized | [Repository guide](repository.md) |

## Cite

If you use `causalrepair`, please cite the paper:

```bibtex
@article{singh2026causalrepair,
  title   = {Policy-Constrained Causal Repair for Tool-Using Agents},
  author  = {Singh, Vikash and Ganguly, Debargha and Chen, Weicong and Goel, Aman and Zhang, Yanyan and
             Hariri, Mohsen and Sankar, Sreehari and Song, Chaoda and Shao, Yuting and Nemecek, Alexander and
             Zafar, Osama and Ye, Kai and Zhang, Biyao and Li, Xinpeng and Wang, Shouren and Yang, Wang and
             Ayday, Erman and Ma, Jing and Chaudhary, Vipin},
  journal = {arXiv preprint arXiv:2612.00565},
  year    = {2026}
}
```
