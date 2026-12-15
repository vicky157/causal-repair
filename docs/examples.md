---
title: Examples
nav_order: 10
---

# Examples

The `examples/` folder has six complete programs. They run offline: none of them needs a model server or an API
key. Run them from the root of the repository, after `pip install -e .`.

| file | what it shows |
|---|---|
| [`01_quickstart.py`](https://github.com/vicky157/causal-repair/blob/main/examples/01_quickstart.py) | a guard in front of a refund tool, with no data |
| [`02_learn_from_logs.py`](https://github.com/vicky157/causal-repair/blob/main/examples/02_learn_from_logs.py) | collect logs, fit a learned guard, deploy it |
| [`03_certified_plans.py`](https://github.com/vicky157/causal-repair/blob/main/examples/03_certified_plans.py) | prove the risk of repair plans after a payment timeout |
| [`04_openai_style_agent.py`](https://github.com/vicky157/causal-repair/blob/main/examples/04_openai_style_agent.py) | the guard inside an OpenAI-style tool-calling loop |
| [`05_anthropic_async_agent.py`](https://github.com/vicky157/causal-repair/blob/main/examples/05_anthropic_async_agent.py) | async tools, the Anthropic message format, and a veto |
| `06_first_disagreement.py` | randomize between two whole policies and gate deployment |

## 1. Quickstart

```bash
python examples/01_quickstart.py
```

A support agent refunds orders. Refunds need the user's "yes", may not pass $100, and may not be more than was
paid. The guard first asks for a "yes", then explains that $80 is more than was paid, then runs the $60 refund:

```text
GUARD: not executed. Before calling refund, list the exact action details to the user and obtain an explicit 'yes'. Then you may call the tool again.
GUARD: not executed. The call violates policy:
- [not_more_than_paid] the refund would exceed the $60.00 paid.
refunded $60.00 on order 42
refund  {'order_id': 42, 'amount': 60.0}    -> confirm_first stratum=confirm_only
refund  {'order_id': 42, 'amount': 80.0}    -> rule_feedback stratum=retry|eligibility
refund  {'order_id': 42, 'amount': 60.0}    -> execute       stratum=retry|none
```

## 2. Learn from logs

```bash
python examples/02_learn_from_logs.py
```

A checkout agent retries a payment after a timeout. The rules allow the retry, so the nearest repair lets it run,
and the customer is charged twice when the first attempt had gone through. The learned guard shows the agent the
payment record first:

```text
after a timeout, predicted harm per option: {'execute': 0.478, 'confirm_first': 0.436, 'verify_first': 0.215} | limit 0.193
nearest  harm 0.195   safe completion 0.805
learned  harm 0.000   safe completion 0.802
```

It writes the fitted guard to `payment_guard.json` in the folder you run it from. [Learn from logs](learn.md)
walks through the same program.

## 3. Certified plans

```bash
python examples/03_certified_plans.py
```

It bounds the risk of four repair plans after a payment timeout, with 300, 3,000 and 30,000 draws, and picks the
closest certified plan. [Certified plans](certify.md) explains the output.

<p align="center">
  <img alt="Risk bounds of four plans after a payment timeout, with 300, 3,000 and 30,000 draws per input and a limit of 0.05. A plain retry is forbidden by the policy. The keyed retry exceeds the limit at every size. Checking first, then a keyed retry, is unresolved with 300 draws, so the guard picks escalation; with 3,000 and 30,000 draws it is certified and picked. Every bound contains the true risk." src="figures/certified-plans-light.svg" width="750">
</p>

## 4. An OpenAI-style agent

```bash
python examples/04_openai_style_agent.py
```

A telecom agent tries to resume a line whose contract has ended. The guard tells the agent the broken rule, and the
agent hands the user to a person. A scripted model stands in for the language model. To use a real one, replace
the `model` function with your client call.

```text
user      I paid my bill. Please go ahead and resume my line.
assistant Let me resume your line.
tool      GUARD: not executed. The call violates policy:
- [contract_ended] the line's contract has ended.
assistant I can't resume it: the contract ended. Transferring you.
tool      Transfer successful
assistant Done.
account: {'status': 'suspended', 'contract_end': '2025-01-31'}
```

## 5. An async Anthropic-style agent

```bash
python examples/05_anthropic_async_agent.py
```

The tools are `async` functions and the messages use `tool_use` and `tool_result` blocks. A veto adds a daily
refund limit that is not part of the policy. The first refund runs. The veto stops the second one:

```text
decisions: [('A7', 'execute'), ('B2', 'daily_limit')]
orders: {'A7': {'paid': 40.0, 'refunded': 40.0}, 'B2': {'paid': 300.0, 'refunded': 0.0}}
```

## 6. Test a learned guard at first disagreement

```bash
python examples/06_first_disagreement.py
```

Fit a payment guard, randomize between it and nearest at the first disagreement on fresh episodes,
then enumerate every backend outcome to compare three policies. See [Test a learned guard](trials.md).
