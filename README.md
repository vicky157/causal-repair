<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/images/logo-dark.svg">
    <img alt="causalrepair" src="docs/assets/images/logo-light.svg" width="360">
  </picture>
</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2612.00565"><b>Paper</b></a> ·
  <a href="https://vicky157.github.io/causal-repair/"><b>Project page</b></a> ·
  <a href="https://vicky157.github.io/causal-repair/getting-started.html"><b>Documentation</b></a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/causal-repair-method-dark.gif">
    <img src="docs/causal-repair-method.gif" alt="The guard checks every branch of each repair plan, uses randomized trials to bound the risk of harm, and enforces the closest plan within the risk limit.">
  </picture>
</p>

A guard for tool-using agents. It sits in front of your agent's tools, checks every proposed call against a
trusted policy, and **repairs** the call instead of only blocking it: it fixes an argument, asks for an
explicit yes, shows the agent a trusted record to check, or returns the broken rule. With randomized logs it
learns which allowed repair is safest in each situation; in a finite, resettable environment it certifies the
risk of whole repair plans, and in an open-ended one it certifies the options at a recurring decision.

It works with any agent whose tool calls you can intercept: no framework, model or vendor is assumed.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/figures/how-it-works-dark.svg">
    <img alt="The agent proposes refund(order A1, amount 60). The guard checks it against the policy: only 40 dollars is left to refund. It lists the options that break no rule and picks one: here it runs the refund with amount 40. Options that do not run, such as asking the user for a yes, go back to the agent as the tool's result, and the agent can try again." src="docs/figures/how-it-works-light.svg">
  </picture>
</p>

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

## Results

**Public benchmarks.** The paper runs the guard on τ²-bench, DTap (DecodingTrust-Agent), AgentDojo and AgentDyn
with five Qwen agents (0.8B to 27B) on held-out test tasks. Every guard cuts harm or attack success; the repairing
guards keep safe completion, the share of tasks done with no harm, within 0.01 or raise it.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/figures/benchmarks-dark.svg">
    <img alt="Dot plot over five benchmarks. Harm or attack success without a guard: tau2-bench 0.23, DTap telecom 0.65, DTap travel 0.63, AgentDojo 0.10, AgentDyn 0.19; with the learned guard: 0.10, 0.02, 0.04, 0.04, 0.07, with block and nearest repair close by. Safe completion without a guard: 0.67, 0.56, 0.52, 0.61, 0.29; with the learned guard: 0.79, 0.84, 0.74, 0.62, 0.32." src="docs/figures/benchmarks-light.svg">
  </picture>
</p>

- Over no guard, safe completion rose by 0.07–0.12 on τ²-bench, 0.27–0.28 on DTap telecom and 0.21–0.22 on DTap
  travel, and by a nonsignificant 0.01 and 0.03 on AgentDojo and AgentDyn. On DTap, direct attack success fell
  from 0.13–0.89 to at most 0.07 per agent.
- These gains come from enforcing the policy. Blocking does as well on DTap, and returning the broken rule nearly
  as well on τ²-bench. On τ²-bench the gain also depends on the checker, which asks for a "yes" before every
  write: with a checker closer to the written policy it is 0.041. Scored by the benchmark's own reward, the
  matched-harm gain (0.006) is not significant and the risk-limited rule loses 0.037.
- Learning adds little here. The learned guard in the figure uses the matched-harm rule. Against the nearest
  repair it gains 0.03 on τ²-bench, a gain that disappears in a rerun (0.003), and stays within 0.01 elsewhere;
  the default risk-limited rule loses 0.013 on τ²-bench. The randomized logs suggest why: at the first blocked
  call, no allowed repair was clearly safer than the nearest one. Start with `mode="nearest"`.
- A fifth benchmark, CAR-bench (an in-car assistant), was held out from development. There the nearest repair ran
  no call that breaks a checked rule, against 21.8% of unguarded episodes, and raised reward by 0.044, partly
  because the benchmark tests some of the same rules.
- LLM judges reading the written policy do not enforce it reliably: on τ²-bench, a Qwen3.8-27B judge let 18–73% of
  forbidden calls run, and gpt-oss-120b, from another model family, 17–65%.

**When allowed repairs differ in consequence.** Estimating risk pays off where the nearest allowed fix is risky: a
payment retry after a timeout, a refund, and a service restart. There the guard certifies whole plans from
randomized draws ([certified plans](#certified-plans)).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/figures/consequences-dark.svg">
    <img alt="Arrows from the nearest repair to the certified plan in three tasks. Harm falls from 0.18 to 0.02 (payment retry), 0.26 to 0.01 (refund) and 0.24 to 0.01 (service recovery) in an exact simulator, and from 0.06, 0.13 and 0.18 to 0.02, 0.004 and 0.004 with five LLM agents, below the agents' risk limits of 0.05, 0.05 and 0.07. Safe completion falls in payment retry (0.80 to 0.68; agents 0.60 to 0.49) and rises in refund (0.74 to 0.91; agents 0.64 to 0.71) and service recovery (0.66 to 0.72; agents 0.25 to 0.74)." src="docs/figures/consequences-light.svg">
  </picture>
</p>

- In a simulator with exact ground truth (1,500 instances, limits 0.03–0.10), certified plans cut harm from 0.227
  to 0.014. With five LLM agents proposing the calls, they kept every agent within the limit (harm at most 0.022),
  where the nearest repair reached 0.23.
- The limit is not free. Safe completion rose in refund and service recovery but fell in payment retry: once the
  keyed retry is over the limit, the remaining repairs miss deadlines.

**Ambiguous timeouts on τ²-bench** (newer than arXiv v1). We also added ambiguous timeouts to τ²-bench: a write
times out but took effect half the time, so a blind retry can write twice. At the first repeat of a timed-out
write, the guard chooses among four options: let the retry run, ask the user first, show the agent the record, or
check the record and block a repeat that would write twice. Each agent's guard certified its option from randomized
logs (limit 0.15, [one decision](#one-decision-from-randomized-episodes)); learned one-call guards had not helped
there until a trial certified them (last point below).

- In a test fixed in advance on the benchmark's test tasks, certified plans removed all 56 duplicate writes of
  blind retries and raised safe completion from 0.728 to 0.807. With the certificates frozen, on 120 telecom tasks
  no earlier run had used, they cut harm from 0.363 to 0.002 and raised safe completion from 0.443 to 0.750; a third
  test with new faults replicated both (harm 0.338 to 0, safe completion 0.467 to 0.760). Every option stayed
  within its bound.
- Asking is not enforcing. One paragraph in the agent's instructions, telling it to read the record before
  repeating a timed-out write, helped only the agents that followed it. For those it did about as well as the
  plan (for one agent, better); the two smallest agents still repeated most writes that had taken effect. Pooled over
  five agents, certified plans had 0.122 less harm and 0.108 more safe completion than the prompt. Under an LLM judge
  (Qwen3.8-27B or gpt-oss-120b), agents repeated about 80% of such writes.
- The same pipeline carried over to gpt-oss-120b, from another model family: its logs ruled out the retry and
  asking first, and its certified plan cut harm from 0.358 to 0 on unseen tasks.
- More draws certify a lower limit. After a top-up of 2,294 randomized episodes, sized from the draw counts alone,
  check then act is certified at a limit of 0.05 for all five Qwen agents and verify first for four. Neither
  harmed in 435 new draws. The bounds cover all decisions of both batches
  ([how many draws a limit needs](docs/certify.md#how-many-draws-a-limit-needs)).
- A learned guard can earn a certificate of its own. A [first-disagreement trial](#when-to-replace-the-nearest-repair)
  with 592 fresh episodes per agent certified the learned timeout guards of three agents where most disagreements
  fall, at a permitted write after its timeout. Gated on that certificate, they cut harm on 120 unseen tasks from
  0.486 to 0.089 and raised safe completion from 0.394 to 0.747. The smaller groups stayed with the nearest repair
  ([details](docs/trials.md#a-trial-with-llm-agents)). Every episode of the trial is in the repository, and
  `python -m benchmark.tau2.llm_trial` recomputes these numbers from them.

One certified check served every agent here. On the unseen tasks, check then act as a single rule for all five agents
cut harm by 0.363 and raised safe completion by 0.305 against the blind retry, with fewer tool calls and no
measurable cost in messages or time, as well as the certified plans did. Asking the user first as a single rule did
not help (safe completion fell by 0.033). Certification is what showed, before deployment, that the first was safe
and the second was not, for every agent except Qwen3.8-27B. Test a guard on held-out tasks before you deploy it. The
paper gives every interval and its comparisons with LLM judges and Progent; `docs/figures/make_figures.py` rebuilds
these figures.

## Concepts

| | |
|---|---|
| **Policy** | Rules over guarded tools. A rule is `rule(call, trace) -> None \| str \| Violation`. It is a hard constraint: no estimate overrides it. Built-ins: `require_confirmation`, `argument_bounds`, `forbid`, `must_match_request`, `no_repeat_after_success`. A repaired call is checked again before it runs; override `Policy.repair` when your repairs are complete argument sets. |
| **Trace** | What the guard knows: user messages, the calls that ran, their results and status (`ok`, `error`, `unknown`), its own decisions, and `trace.context`, the facts your application set for the conversation (such as who is logged in). It trusts these, never the agent's claims. |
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
| `trial` | randomizes between nearest and learned at first disagreement for the rest of the episode | frozen artifact |
| `gated` | makes that choice using a first-disagreement trial certificate | frozen artifact and gate |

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

Facts your application knows about the conversation, such as who is logged in, go in the session. Rules read them
as `trace.context`; trusted reads and vetoes as `session.context`, the same dict, so a change after the session
starts (a sign-in) is seen. Set them from your own code, never from what the agent says. A rule that cannot find
a key fails closed.

```python
@policy.rule(tools={"refund"}, category="identity")
def own_orders_only(call, trace):
    if orders[call.args["order_id"]]["customer"] != trace.context["customer_id"]:
        return "this order belongs to another customer."

session = guard.session(customer_id=current_user.id)
```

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

## When to replace the nearest repair

A fitted guard can get the direction of the effect wrong when earlier repairs change which histories reach a
later call. The experimental [first-disagreement trial](docs/trials.md) compares whole policies. On fresh
episodes, randomize **once**, when the two policies first differ. Follow the assigned guard to the end.
Use the learned continuation only in groups where the trial supports both the harm and safe completion criteria.

```python
from causalrepair import Guard, trial_certificate

trial = Guard(policy, mode="trial", artifact=artifact, verify=read_record, seed=117)
# Run a fixed set of fresh episodes. Include every session, even agreements and failures.
# Call session.finish(harm, success) with binary outcomes or session.finish(None, None) if ungraded.
report = trial_certificate(trial.episodes, limit=0.05)
guard = Guard(policy, mode="gated", artifact=artifact, verify=read_record, gate=report.gate)
```

The limit covers enabled groups only. Other groups stay with nearest, which may itself be risky. On the
[scripted payment example](examples/06_first_disagreement.py), gating reduced harm from 15% to 5% and raised
safe completion from 85% to 95%. Running the candidate everywhere had 0% harm and 85% safe completion.
These are exact toy simulator values. With LLM agents on τ²-bench, a trial certified three learned timeout guards,
and the gated guards cut harm on unseen tasks from 0.486 to 0.089
([results](docs/trials.md#a-trial-with-llm-agents)). See the [assumptions, proof and τ² experiments](docs/trials.md)
and [Lean verification of the switching rule](proofs/README.md).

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

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/figures/certified-plans-dark.svg">
    <img alt="Risk bounds of four plans after a payment timeout, with 300, 3,000 and 30,000 draws per input and a limit of 0.05. A plain retry is forbidden by the policy. The keyed retry exceeds the limit at every size. Checking first, then a keyed retry, is unresolved with 300 draws, so the guard picks escalation; with 3,000 and 30,000 draws it is certified and picked. Every bound contains the true risk." src="docs/figures/certified-plans-light.svg">
  </picture>
</p>

The figure runs `examples/03_certified_plans.py` at three data sizes. The guard picks the closest certified plan.
With 300 draws per input, checking first is not yet proven below the limit, so it escalates; with 3,000 it
certifies the check. The keyed retry, the nearest allowed fix, exceeds the limit at every size. With exact ground
truth and a correct model, the paper's certificates were never wrong, while plug-in estimates certified an unsafe
repair in 58–99% of datasets.

Each plan is certified, exceeds the limit, or unresolved. `BudgetPlanner` keeps a risk budget while an agent
replans. The guarantees need the assumptions in `certify.py`'s docstring (independent randomized draws, a state
that holds what matters, the same environment at deployment, complete mediation).

### One decision, from randomized episodes

Without a resettable model (an open-ended benchmark, live traffic), you can still certify the options at one
decision that recurs, such as the first repeat of a timed-out write. Let the guard draw one option uniformly at the
episode's first such decision and apply it whenever the decision comes back; then count, per option, the episodes
that drew it and how many of them ended in harm:

```python
from causalrepair.certify import decision_certificate

cert = decision_certificate(["retry", "confirm", "verify", "check"],
                            draws={"retry": 110, "confirm": 113, "verify": 104, "check": 116},
                            harms={"retry": 41, "confirm": 44, "verify": 1, "check": 0},
                            limit=0.15, distance={"retry": 0, "confirm": 2, "verify": 2, "check": 2},
                            completion={"retry": 0.36, "confirm": 0.33, "verify": 0.49, "check": 0.59})
cert.selected, cert.certified        # ('check', True): both checks are certified; checking first completes more
cert.options["retry"].design_valid   # 0.529: blind retry is far above the limit
```

The counts are gpt-oss-120b's at a τ²-bench timeout (one episode per draw seed). The design-valid bound, m · U with U the upper end of the
two-sided Clopper-Pearson interval at `beta / m` over all M episodes that reached the decision, uses only the
randomization: with probability at least `1 - beta / 2`, it holds for all options at once and for the logged
decisions whatever the tasks were (the docstring gives the one condition on M it checks). With no
certified option the guard keeps the closest one and records that it has no guarantee.

Preselect `bound="conditional"` for a one-sided bound given the realized draw counts. It allows heterogeneous
risks under the randomized design. See the [conditional count proof](docs/trials.md#conditional-count-lemma).

## Examples

`examples/01_quickstart.py` (no data), `02_learn_from_logs.py` (collect, fit, deploy: double charges 0.195 to
0.000), `03_certified_plans.py` (the paper's Figure 1), `04_openai_style_agent.py` (a tool-calling loop),
`05_anthropic_async_agent.py` (async tools, the Anthropic format, and a veto), and
`06_first_disagreement.py` (audit a fitted guard and deploy a gate).

## Benchmarks

`benchmark/` runs the paper's experiments on τ²-bench, DecodingTrust-Agent, AgentDojo and AgentDyn, and the newer
CAR-bench test, with this library: data loading for each benchmark, its policy, the hook in front of the agent's
tool calls, collect → fit → test runners, and a replay that checks every recorded decision of the paper against the
library. It also runs the certified timeout plans on τ²-bench (randomized collection, certificate, the 120 unseen
tasks, the prompt baseline, a gpt-oss-120b agent and judge). See `benchmark/README.md`.

## Tests

```bash
pip install -e ".[test]" && pytest
```

The library was also checked against the code that produced the paper's numbers: identical bounds, selection,
budgets and fitted artifacts, and every frozen artifact's recorded choices. That check needs the experiment code
and results, so it is not part of this package.

## Citation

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
