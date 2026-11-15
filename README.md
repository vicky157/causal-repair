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
from causalrepair import Guard, Policy, require_confirmation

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
the model as the tool's output, exactly as you would any tool result. Wrappers keep each tool's name, docstring and
signature, and `async def` tools stay async, so they drop into agent frameworks unchanged.

## Concepts

| | |
|---|---|
| **Policy** | Rules over guarded tools. A rule is `rule(call, trace) -> None \| str \| Violation`. It is a hard constraint: no estimate overrides it. Built-ins: `require_confirmation`, `argument_bounds`, `forbid`, `must_match_request`, `no_repeat_after_success`. A repaired call is checked again before it runs; override `Policy.repair` when your repairs are complete argument sets. |
| **Trace** | What the guard knows: user messages, the calls that ran, their results and status (`ok`, `error`, `unknown`), and its own decisions. It trusts user messages and tool results, never the agent's claims. |
| **Menu** | The options the policy allows for a call: `execute` (if no rule breaks), `arg_repair` (if every broken rule offers a fix), `confirm_first`, `verify_first` (if you give a trusted read), `rule_feedback`, `generic_deny`, plus your own `Intervention`s. Nothing on the menu ever runs a broken rule. |
| **Nearest repair** | The closest option on the menu (distances 0, 0.5, 2). The default, needs no data. |
| **Stratum** | A coarse summary of the situation, used to learn: `[retry|][domain|][tool class|][after_unknown|]violation class`. |
| **Veto** | Your own check after the guard's decision (a reviewer model, a human approval, a limit kept elsewhere). It can stop a call, never run one the guard stopped. |

## Modes

| mode | what the guard does | needs |
|---|---|---|
| `off` | runs everything, logs which calls broke a rule | — |
| `block` | denies every call that breaks a rule | — |
| `feedback` | returns the broken rules | — |
| `nearest` | the nearest repair | — |
| `collect` | randomizes among the allowed options, logs exact probabilities | — |
| `learned` | picks with a frozen `Artifact` | logs from `collect` |

## Connecting your agent

Every call must pass through the session. Use the form that fits how your agent runs its tools:

| your agent | use |
|---|---|
| calls Python functions | `tools = session.tools([refund, lookup])`: drop-in wrappers |
| has the function for each call | `reply = session.run(call, fn)`, or `await session.arun(call, fn)` |
| runs tools itself (an SDK, an environment, an MCP client) | `reply = session.call(call, execute)`, or `await session.acall(call, execute)` |
| needs full control | `d = session.review(call)`; if `d.allowed`, run `d.call`, then `session.observe(d.call, result, status)` |

`execute(call)` receives the call to run, with repaired arguments after an argument repair. It returns the result,
or `ToolResult(content, status)` to report "error" or "unknown" (may or may not have taken effect) itself. An
exception counts as an error, a `TimeoutError` as unknown. With `raise_errors=True` the guard records the failure
and raises the exception again, so your framework's own error handling still runs.

```python
from causalrepair import ToolCall, ToolResult

def execute(call):                                  # how your framework runs a tool
    out = env.run_tool(call.name, call.args)
    return ToolResult(out.text, "error" if out.failed else "ok")

reply = session.call(ToolCall(tc.name, tc.args, tc.id), execute)
reply.content          # the tool's result, or the guard's message when reply.status == "blocked"
```

Tell the guard what the user says (`session.user(text)`): rules such as `require_confirmation` read it, and that
rule warns if no user message was ever recorded. With a chat format, `adapters.sync(session, messages)` does it for
you. It reads only text, so a tool result is never taken for something the user said. The adapters accept plain
dicts and the official SDKs' objects.

**OpenAI-style** (OpenAI, vLLM, LiteLLM and many SDKs):

```python
from causalrepair.adapters import from_openai, sync, tool_message

sync(session, messages)
for tc in message.tool_calls:
    call = from_openai(tc)
    messages.append(tool_message(tc, session.run(call, TOOLS[call.name])))
```

**Anthropic Messages** (`tool_use` and `tool_result` blocks):

```python
from causalrepair.adapters import from_anthropic, sync, tool_result, tool_uses

messages.append({"role": "assistant", "content": response.content})
sync(session, messages)
results = []
for block in tool_uses(response):
    call = from_anthropic(block)
    results.append(tool_result(block, session.run(call, TOOLS[call.name])))
messages.append({"role": "user", "content": results})
```

## Your own checks

A veto runs after the guard's decision on every reviewed call, for checks the policy does not express as rules:
a reviewer model, a human approval, a limit kept elsewhere. It returns `None` to let the decision stand, or a
`Veto` to stop the call:

```python
from causalrepair import Veto

def manager_approval(call, decision, session):
    if decision.allowed and call.args["amount"] > 500 and not approved(call):
        return Veto("GUARD: not executed. Refunds above $500 need a manager's approval.", "manager_hold")

guard = Guard(policy, mode="nearest", vetoes=[manager_approval])
```

The stopped call is logged with `chosen="manager_hold"`, and a veto can add fields to the decision's log record
(`decision.log`). In collection, veto only where the deployed guard will veto too: a vetoed call is not one of the
randomized options. Two more hooks: `Guard(message=fn)` replaces what the agent sees for any call that does not
run, and a custom `chooser` with a `call` parameter receives the proposed call.

## Learning which repair is safest

```python
collector = Guard(policy, mode="collect", verify=read_record, seed=0, log="logs/worker-0.jsonl")
for task in training_tasks:
    s = collector.session()
    ... run your agent with s.tools(...) ...
    s.finish(harm=audit_harm(task), success=task_done(task))      # appended to the log file

artifact = Artifact.fit("logs/")                 # fitted-Q over strata, safe policy improvement
artifact.save("guard.json")

guard = Guard(policy, mode="learned", artifact=Artifact.load("guard.json"), verify=read_record)
```

`Artifact.fit` takes the episodes themselves (`collector.episodes`) or log files and directories (collect in
several processes with one log file each). It estimates, for each stratum, the harm and safe completion that follow
each option. The **risk-limited** rule (`rule="risk"`, default) takes the closest option whose predicted harm is
within the nearest repair's average harm; the **matched-harm** rule (`rule="matched"`) stays as close as the
nearest repair and picks the option with the highest predicted safe completion among those no more harmful.
Predictions are point estimates over coarse strata: test the frozen guard on held-out tasks before trusting it.
Interventions such as `verify_first` are offered at most once per tool and episode (`once=`), but never the step
the policy itself requires (a missing confirmation).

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

## Examples

`examples/01_quickstart.py` (no data), `02_learn_from_logs.py` (collect, fit, deploy: double charges 0.195 to
0.000), `03_certified_plans.py` (the paper's Figure 1), `04_openai_style_agent.py` (a tool-calling loop),
`05_anthropic_async_agent.py` (async tools, the Anthropic format, and a veto).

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
