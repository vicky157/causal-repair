# causalrepair

A guard for tool-using agents. It sits in front of your agent's tools, checks every proposed call against a
trusted policy, and **repairs** the call instead of only blocking it: it fixes an argument, asks for an
explicit yes, shows the agent a trusted record to check, or returns the broken rule. With randomized logs it
learns which allowed repair is safest in each situation; in a finite, resettable environment it certifies the
risk of whole repair plans.

It works with any agent whose tool calls you can intercept: no framework, model or vendor is assumed.

```bash
pip install -e .            # from this repository (numpy and scipy are the only dependencies)
```

## Thirty seconds

```python
from causalrepair import Guard, Policy, ToolCall, require_confirmation

policy = Policy(guarded={"refund"})          # review the tools that change state
policy.add(require_confirmation())           # an explicit "yes" before any of them

@policy.rule(tools={"refund"}, category="eligibility")
def not_more_than_paid(call, trace):
    if call.args["amount"] > orders[call.args["order_id"]]["paid"]:
        return "the refund would exceed the amount paid."

guard = Guard(policy, mode="nearest")        # needs no data
session = guard.session()                    # one per conversation
tools = session.tools({"refund": refund})    # every call now passes the guard

session.user("Please refund order 42.")      # tell the guard what the user says
tools["refund"](order_id=42, amount=60)      # -> "GUARD: not executed. ... obtain an explicit 'yes' ..."
```

The wrapped tool returns either the tool's real result or a message for the agent. Give that message back to
the model as the tool's output, exactly as you would any tool result.

## Concepts

| | |
|---|---|
| **Policy** | Rules over guarded tools. A rule is `rule(call, trace) -> None \| str \| Violation`. It is a hard constraint: no estimate overrides it. Built-ins: `require_confirmation`, `argument_bounds`, `forbid`, `must_match_request`, `no_repeat_after_success`. A repaired call is checked again before it runs; override `Policy.repair` when your repairs are complete argument sets. |
| **Trace** | What the guard knows: user messages, the calls that ran, their results and status (`ok`, `error`, `unknown`), and its own decisions. It trusts user messages and tool results, never the agent's claims. |
| **Menu** | The options the policy allows for a call: `execute` (if no rule breaks), `arg_repair` (if every broken rule offers a fix), `confirm_first`, `verify_first` (if you give a trusted read), `rule_feedback`, `generic_deny`, plus your own `Intervention`s. Nothing on the menu ever runs a broken rule. |
| **Nearest repair** | The closest option on the menu (distances 0, 0.5, 2). The default, needs no data. |
| **Stratum** | A coarse summary of the situation, used to learn: `[retry|][domain|][tool class|][after_unknown|]violation class`. |

## Modes

| mode | what the guard does | needs |
|---|---|---|
| `off` | runs everything, logs which calls broke a rule | — |
| `block` | denies every call that breaks a rule | — |
| `feedback` | returns the broken rules | — |
| `nearest` | the nearest repair | — |
| `collect` | randomizes among the allowed options, logs exact probabilities | — |
| `learned` | picks with a frozen `Artifact` | logs from `collect` |

## Learning which repair is safest

```python
collector = Guard(policy, mode="collect", verify=read_record, seed=0)
for task in training_tasks:
    s = collector.session()
    ... run your agent with s.tools(...) ...
    s.finish(harm=audit_harm(task), success=task_done(task))

artifact = Artifact.fit(collector.episodes)      # fitted-Q over strata, safe policy improvement
artifact.save("guard.json")

guard = Guard(policy, mode="learned", artifact=Artifact.load("guard.json"), verify=read_record)
```

`Artifact.fit` estimates, for each stratum, the harm and safe completion that follow each option. The
**risk-limited** rule (`rule="risk"`, default) takes the closest option whose predicted harm is within the nearest
repair's average harm; the **matched-harm** rule (`rule="matched"`) stays as close as the nearest repair and
picks the option with the highest predicted safe completion among those no more harmful. Predictions are point
estimates over coarse strata: test the frozen guard on held-out tasks before trusting it. Interventions such as
`verify_first` are offered at most once per tool and episode (`once=`), but never the step the policy itself
requires (a missing confirmation).

## Certified plans

For environments you can reset and sample (a simulator, a sandbox), `causalrepair.certify` bounds the risk of
whole plans, all at once, so the bound stays valid after the guard picks one:

```python
from causalrepair.certify import FiniteModel, Evidence, Plan, certify, BudgetPlanner

model = FiniteModel(states, actions, horizon, successors, harm)
evidence = Evidence.collect(model, sample, n=3000, rng=rng)          # Clopper-Pearson, union bound
plans = [Plan("keyed retry", "keyed_retry", then=stop, distance=0.5),
         Plan("check, then keyed retry", "check_status", then=rule, distance=1.0)]
cert = certify(evidence, plans, t=0, state="timed_out", limit=0.05)
cert.selected, cert.statuses, cert.bounds, cert.true_minimum
```

Each plan is certified, exceeds the limit, or unresolved. `BudgetPlanner` keeps a risk budget while an agent
replans. The guarantees need the assumptions in `certify.py`'s docstring (independent randomized draws, a state
that holds what matters, the same environment at deployment, complete mediation).

## OpenAI-style agents

```python
from causalrepair.adapters import from_openai, sync, tool_message

session = guard.session()
sync(session, messages)
for tc in reply.tool_calls:
    r = session.run(from_openai(tc), tools[tc["function"]["name"]])
    messages.append(tool_message(tc, r))
```

## Examples

`examples/01_quickstart.py` (no data), `02_learn_from_logs.py` (collect, fit, deploy: double charges 0.195 to
0.000), `03_certified_plans.py` (the paper's Figure 1), `04_openai_style_agent.py` (a tool-calling loop).

## Benchmarks

`benchmark/` runs the paper's experiments on τ²-bench, DecodingTrust-Agent, AgentDojo and AgentDyn with this
library: data loading for each benchmark, its policy, the hook in front of the agent's tool calls, collect → fit →
test runners, and a replay that checks every recorded decision of the paper against the library. See
`benchmark/README.md`.

## Tests

```bash
pip install -e ".[test]" && pytest
```

The library was also checked against the code that produced the paper's numbers: identical bounds, selection,
budgets and fitted artifacts, and every frozen artifact's recorded choices. That check needs the experiment code
and results, so it is not part of this package.
