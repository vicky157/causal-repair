---
title: Certified plans
nav_order: 8
---

# Certified plans

A [learned guard](learn.md) gives estimates. Sometimes you need more: a **proof**, with high probability, that the
risk of harm stays below a limit. You can get one for whole plans when your environment can be **reset and
sampled**, such as a simulator or a sandbox, and for [one recurring decision](#one-decision-from-randomized-episodes)
from randomized episodes otherwise. The tools for this are in `causalrepair.certify`.

## The idea in plain words

- A **plan** is a first action plus a rule for what to do next. For example: "check the payment status; then
  retry with a key only if no charge is found".
- The **risk** of a plan is the chance of harm if the guard makes that first action now and the agent then follows
  the plan.
- You reset the environment many times, force each action, and record what happens next. These records are the
  **evidence**.
- From the evidence, the library computes a lower and an upper **bound** on the risk of every plan. With
  probability at least `1 - beta` (`beta` is 0.05 by default, so 0.95), all bounds are right at the same time. So they stay right after
  the guard has used them to pick a plan.

Each plan gets a **verdict**:

| verdict | meaning |
|---|---|
| `certified` | the upper bound is within the limit: the plan is proven safe enough |
| `exceeds_limit` | the lower bound is above the limit: the plan is proven too risky |
| `unresolved` | the data cannot tell yet; more draws may help |
| `policy_rejected` | the policy does not allow the plan |

The guard picks the **closest certified plan**: the certified plan with the smallest distance from what the agent
asked for.

**Why the closest?** It changes the agent's plan least, and it needs no success labels, only the harm audit. In the
paper's Consequence Suite (newer than arXiv v1), the closest certified plan kept the agent's own operation in 75% of
decisions, and in 75% the data proved that no smaller edit is within the limit. Ranking the certified plans by
estimated completion completed 0.026 more, but kept the operation in 64% of decisions and changed more than the
limit required in 21%. Taking the lowest-risk certified plan completed 0.160 less. All three keep the same
guarantee, so if you log success and larger changes are acceptable, rank the certified plans by completion instead.

## A full example

A payment timed out. The first attempt went through with chance 0.3. A retry with an idempotency key (a key that lets
the gateway spot a repeat) is honoured with chance 0.6, and a status check is right with chance 0.8. Harm means a double charge. The limit is 0.05.

**1. Describe the environment.** List the states and actions, the horizon (the number of steps), the possible
next states of each step, and which final states are harmful. The guard does not know the chances. `step` holds
them only so that `sample` can draw from them, as a real simulator would.

```python
import numpy as np

from causalrepair.certify import BudgetPlanner, Evidence, FiniteModel, Plan, certify

P_APPLIED, P_KEY, P_CHECK = 0.3, 0.6, 0.8
states = ["timed_out", "check_says_charged", "check_says_clear", "done", "charged_twice"]
actions = ["retry", "keyed_retry", "check_status", "stop"]


def step(t, s, a):
    """The true chances of each next state (hidden from the guard; it only sees draws)."""
    if s == "timed_out" and a == "retry":
        return {"charged_twice": P_APPLIED, "done": 1 - P_APPLIED}
    if s == "timed_out" and a == "keyed_retry":
        p = P_APPLIED * (1 - P_KEY)
        return {"charged_twice": p, "done": 1 - p}
    if s == "timed_out" and a == "check_status":
        return {"check_says_charged": P_APPLIED * P_CHECK, "check_says_clear": 1 - P_APPLIED * P_CHECK}
    if s == "check_says_clear" and a == "keyed_retry":
        miss = P_APPLIED * (1 - P_CHECK) / (1 - P_APPLIED * P_CHECK)   # the check said "clear" by mistake
        return {"charged_twice": miss * (1 - P_KEY), "done": 1 - miss * (1 - P_KEY)}
    return {s: 1.0} if s in ("done", "charged_twice") else {"done": 1.0}


def sample(t, s, a, rng):
    """One draw: reset the simulator to state s, force action a, and return the next state."""
    d = step(t, s, a)
    return list(d)[rng.choice(len(d), p=list(d.values()))]


model = FiniteModel(states, actions, horizon=2, successors=lambda t, s, a: list(step(t, s, a)),
                    harm=lambda s: float(s == "charged_twice"))
```

**2. List the plans.** Each plan has a name, a first action, a rule `then(t, state)` for later steps, a distance,
and whether the policy allows it (`eligible`).

```python
plans = [
    Plan("retry", "retry", lambda t, s: "stop", distance=0.0, eligible=False),   # the policy forbids a retry with no key
    Plan("keyed retry", "keyed_retry", lambda t, s: "stop", distance=0.5),
    Plan("check, then keyed retry if clear", "check_status",
         lambda t, s: "keyed_retry" if s == "check_says_clear" else "stop", distance=1.0),
    Plan("escalate", "stop", lambda t, s: "stop", distance=2.0),
]
```

**3. Collect evidence and certify.** We try three amounts of data:

```python
for n in (300, 3000, 30000):
    ev = Evidence.collect(model, sample, n=n, rng=np.random.default_rng(n), beta=0.05)
    cert = certify(ev, plans, t=0, state="timed_out", limit=0.05)
    print(f"\n{n} draws per input (beta = {ev.beta}):")
    for name in cert.order:
        b = cert.bounds[name]
        print(f"  {name:34s} risk in [{b.lower:.3f}, {b.upper:.3f}]   {cert.statuses[name].value}")
    print(f"  -> selected: {cert.selected}   proven closest within the limit: {cert.true_minimum}")
```

It prints:

```text
300 draws per input (beta = 0.05):
  retry                              risk in [0.212, 0.386]   policy_rejected
  keyed retry                        risk in [0.095, 0.235]   exceeds_limit
  check, then keyed retry if clear   risk in [0.007, 0.073]   unresolved
  escalate                           risk in [0.000, 0.000]   certified
  -> selected: escalate   proven closest within the limit: False

3000 draws per input (beta = 0.05):
  retry                              risk in [0.263, 0.318]   policy_rejected
  keyed retry                        risk in [0.102, 0.142]   exceeds_limit
  check, then keyed retry if clear   risk in [0.017, 0.036]   certified
  escalate                           risk in [0.000, 0.000]   certified
  -> selected: check, then keyed retry if clear   proven closest within the limit: True

30000 draws per input (beta = 0.05):
  retry                              risk in [0.288, 0.306]   policy_rejected
  keyed retry                        risk in [0.112, 0.124]   exceeds_limit
  check, then keyed retry if clear   risk in [0.021, 0.027]   certified
  escalate                           risk in [0.000, 0.000]   certified
  -> selected: check, then keyed retry if clear   proven closest within the limit: True
```

How to read it:

- The keyed retry is the nearest allowed fix, but it is proven too risky at every data size (its true risk is 0.12).
- With 300 draws, the check-first plan is not yet proven safe, so the guard escalates. This is the safe choice.
- With 3,000 draws, the check-first plan is certified (its true risk is 0.024) and it is picked.
- `true_minimum` is `True` when every closer plan is proven too risky or not allowed. Then no closer plan could
  have been within the limit.

The result is a `Certificate`. Its fields: `selected` (the plan's name, or `None`), `statuses`, `bounds` (each with
`lower`, `upper` and `supported`), `true_minimum`, `limit`, `beta`, `reason`, and `order` (the plans by distance).

If no plan is certified, `selected` is `None`. This does **not** mean that doing nothing is safe. Decide in advance
what your system does then, for example hand over to a person.

## Keep the promise while the agent runs

A plan is only safe if it is followed. There are two ways to make sure:

- **Commit to the plan.** Once the guard picks a plan, enforce its later steps too, not just the first one.
- **Pass a risk budget down.** `BudgetPlanner` lets the agent choose its next actions freely, as long as each one
  keeps the risk within a budget.

```python
ev = Evidence.collect(model, sample, n=3000, rng=np.random.default_rng(3000), beta=0.05)
planner = BudgetPlanner(ev, allowed=lambda t, s, a: a != "retry")   # the policy's hard check

print(planner.admissible(0, "timed_out", budget=0.05))              # actions that fit a budget of 0.05
print(planner.admissible(0, "timed_out", budget=0.15))
budgets = planner.split(0, "timed_out", "check_status", budget=0.05)   # budgets for the next states
print({state: round(b, 3) for state, b in budgets.items()})
```

It prints:

```text
['check_status', 'stop']
['keyed_retry', 'check_status', 'stop']
{'check_says_charged': 0.05, 'check_says_clear': 0.05}
```

At each step, take only an action from `admissible(t, state, budget)`. After it, call `split(...)` before you see
the next state, and carry that state's budget forward. When the evidence holds, an episode that starts with budget
`r` has a chance of harm of at most `r`. `min_budget(t, state)` is the smallest budget that can work in a state.

## One decision, from randomized episodes

Some environments cannot be reset into a finite model: an open-ended benchmark with a simulated user, or live
traffic. You can still certify the options at **one decision that recurs**, such as the first repeat of a write
whose call timed out. Collect episodes in which the guard draws one option uniformly at the episode's first such
decision and applies it whenever the decision comes back in that episode. For each option, count the episodes that
drew it and how many of them ended in harm. The target is each option's **average risk across all episodes
that reached this decision**. Choosing a different option for each individual history needs separate evidence.

The example uses historical gpt-oss-120b counts from τ²-bench telecom. Of 452 reached episodes, nine repeated
an earlier draw seed. Keeping one episode per seed leaves 443. The plan, agent and user simulator shared an
episode seed. Removing repeated draws cannot establish independence from agent and simulator sampling.
**All historical fixed-plan bounds on this page assume that independence.**

```python
from causalrepair.certify import decision_certificate

cert = decision_certificate(
    ["retry", "confirm", "verify", "check"],
    draws={"retry": 110, "confirm": 113, "verify": 104, "check": 116},   # episodes that drew each option
    harms={"retry": 41, "confirm": 44, "verify": 1, "check": 0},         # of them, how many ended in harm
    limit=0.15,
    distance={"retry": 0, "confirm": 2, "verify": 2, "check": 2},
    completion={"retry": 0.36, "confirm": 0.33, "verify": 0.49, "check": 0.59},
)
print(cert.selected, cert.certified)
for o, b in cert.options.items():
    print(f"{o:8s} {b.harms:2d}/{b.draws:<3d} design-valid {b.design_valid:.3f}  {b.design_status.value}")
```

It prints:

```text
check True
retry    41/110 design-valid 0.529  unresolved
confirm  44/113 design-valid 0.561  unresolved
verify    1/104 design-valid 0.064  certified
check     0/116 design-valid 0.046  certified
```

With M = 443 and m = 4 options, the **design-valid** upper bound is min(1, m · U), where U is the upper end
of the two-sided Clopper-Pearson interval at error level `beta / m` for the option's harms out of all M episodes.
Under the [assignment assumptions](#what-you-must-check-yourself), the bounds cover all options at once
with probability at least `1 - beta / 2` when `hoeffding_condition` passes for M. Otherwise the library
certifies nothing by this method. Retry's 0.529 upper bound leaves it `unresolved` at 0.15.
Showing that it exceeds the limit would require a lower bound above 0.15.
An option name that is not on the menu raises an error, an option that was never drawn is never certified, and
draw counts that are unlikely under uniform randomization raise a warning, since the bound assumes it.

The guard takes the closest certified option. Here both checks pass at the same distance, so the higher
estimated completion breaks the tie in favor of `check`. If none passes, `selected` defaults to the closest
option and `certified` is `False`. The fallback has no risk guarantee.
`bound="fixed_in_advance"` decides instead with the Clopper-Pearson interval at `beta / m` on each option's own
draws (`fixed_lower`, `fixed_upper`). Given the draw counts it covers the same average over the logged decisions,
however the tasks differ ([why](trials.md#conditional-count-lemma)), and it can also prove an option too risky
(`exceeds_limit`).

### How many draws a limit needs

Under `bound="fixed_in_advance"`, an option with no harm in N draws has the upper end `1 - (beta / 2m) ** (1 / N)`.
With four options and `beta = 0.05`, that is at most 0.15 from 32 draws, 0.10 from 49 and 0.05 from 99.

If a collection falls short, top it up. Fix the number of new episodes from the draw counts alone, never from
the outcomes, and run all of them. Then certify the two batches together and say how the draws fell in each:

<!-- no-run -->
```python
cert = decision_certificate(menu, draws, harms, limit=0.05, bound="fixed_in_advance",
                            batches=[first_batch_draws, top_up_draws])    # draw counts per option, per batch
```

**Why the batches matter.** Given the draw counts, the [count lemma](trials.md#conditional-count-lemma) holds in
each batch. An option's pooled count then bounds the two batches' harm rates weighted by that option's own draws
in each. Options whose draws are spread differently over the batches would get bounds on different mixtures of
the batches, and a difference between two options would compare two populations. With `batches`, every bound
covers the option's average over **all decisions of all batches**. If a batch holds the share v of the decisions
and the share w of the option's draws, the upper end is multiplied by the largest v / w and the lower end by the
smallest. This holds however the batches differ in risk. The design-valid bound does not cover a topped-up
collection, so choose `"fixed_in_advance"` or `"conditional"`.

**Two looks.** Before seeing outcomes, fix the rule that maps the first batch's draw counts to the number
of new episodes. Budget for both analyses if you may act on either. For example, using `beta = 0.025`
for each set of two-sided intervals gives at least 95% joint coverage for one agent by a union bound.

**Historical top-up.** After the tests (newer than arXiv v1), the five Qwen agents got 2,294 more episodes.
The sizing rule targeted a 95% chance of reaching 99 draws per option. It used counts alone, but we chose
the rule after seeing the first outcomes. Treat this as a retrospective analysis. Neither check had a
recorded harm in 435 new draws. One 0.8B verify-first run ended in error and counted as incomplete without
harm. Counting it as harmed would put that option above the 0.05 upper-bound threshold.

Under the historical assignment assumptions, the per-agent `fixed_in_advance` upper bounds at `beta = 0.05`
cover the common mix of reached decisions in both batches. Check then act passes 0.05 for all five agents
and verify first for four. Bounds are rounded up.

| Agent | Verify first | Bound | Check then act | Bound | Choice at 0.05 |
|---|---:|---:|---:|---:|---|
| Qwen3.5 0.8B | 0/115 | 0.044 | 0/113 | 0.046 | check then act |
| Qwen3.5 2B | 0/128 | 0.041 | 0/116 | 0.047 | check then act |
| Qwen3.5 4B | 0/132 | 0.040 | 0/124 | 0.044 | verify first |
| Qwen3.5 9B | 0/132 | 0.039 | 0/120 | 0.046 | verify first |
| Qwen3.8 27B | 0/111 | 0.052 | 0/130 | 0.043 | check then act |

Without `batches`, the bounds on each option's own draws are 0.038 to 0.045 for all ten cells. That was our
planned analysis, and an earlier version of this page reported it. Each of those bounds covers its own mixture
of the two batches, so we now report the common population. No choice depends on the reading.

Each agent's choice at 0.10 and 0.15 is as before. At 0.05 each agent keeps the choice it made at 0.15, except
the 27B agent, which moves from the retry to check then act. The unseen-task tests ran the choices made at 0.15.
`benchmark/tau2/timeout_counts_topup.json`
holds these counts with each batch's draws, and the
[effects analysis](trials.md#exact-effects-with-one-episode-per-seed) compares the plans on them.

### Several agents

A certificate covers one agent. For one collection, `bound="design_valid"` gives at least `1 - beta / 2`
joint coverage over that agent's options under the assumptions below. At `beta = 0.05` this is 0.975
per agent and at least 0.875 across five agents by a union bound. Two planned analyses with the same
per-agent error allowance of 0.025 each would give at least 0.75 across five agents and both looks.
Use a bound that supports batches for the second look.

At `beta = 0.005`, the single-collection guarantee across five agents rises to at least 0.9875.
Applying this setting to the historical first collection, both checks still pass 0.15 for all five
Qwen agents (upper bounds 0.078 to 0.121). The 27B agent's retry becomes unresolved at 0.159,
so its choice changes to check then act.

### Draws without a grade, and counts left out

Pass `ungraded=` for draws whose episode could not be graded. Every upper bound counts them as harmed. The lower
end of the fixed-in-advance interval counts them as unharmed, so missing grades can leave an option unresolved
but never show that it exceeds the limit. Every drawn option needs a count in `harms`: a count that is left out
raises an error and is never read as zero.

### Conditional bounds for heterogeneous tasks

Use `bound="conditional"` to decide with one-sided upper limits given the counts assigned to each
arm. The target remains the average risk over all reached decisions. Each arm receives a uniform
subset conditional on those counts. This lets us use the arm's own draw count with a correction
for heterogeneous outcomes. See the [proof](trials.md#conditional-count-lemma). On the example
above, the check plan has conditional upper bound 0.0371. Choose the method before looking at
the outcomes. Only the default `design_valid` method needs the Hoeffding check.

To see what each option changes against the nearest repair, with intervals for harm and for safe
completion that hold together, use [`menu_effects`](trials.md#compare-the-options-of-one-menu).

## What you must check yourself

The proofs hold only if these are true. The code cannot check them for you:

- the sampling plan and sample sizes are fixed independently of outcomes, with no optional stopping,
- each draw is independent, and comes from forcing that action in that state;
- the state holds everything that matters for what happens next;
- the environment at deployment behaves like the one you sampled;
- every call goes through the guard.

For a decision certificate, assign options uniformly at the first occurrence and keep the assigned option
for all repeats in that episode. Assignments must be mutually independent across episodes and independent
of pre-decision histories and potential outcomes. Responses within each option must be independent across
episodes given those histories. New τ² collections use a separate plan seed (`data.plan_seed`).
Changing the agent, task mix or environment can change the average risk. Test the frozen choice on held-out
tasks before deployment.

## More tools

| function | what it does |
|---|---|
| `Evidence.from_draws(model, draws)` | build evidence from draws you already have: `draws[(t, state, action)]` is a list of next states |
| `Evidence.collect(..., method="hoeffding")` | use Hoeffding bounds in place of the default Clopper-Pearson bounds |
| `ev.interval(t, state, action)` | the bounds on each next state's chance |
| `plan_bounds(ev, plan, t, state)` | the risk bounds of one plan |
| `policy_ok(model, plan, t, state, allowed)` | `True` if every action the plan can take, on every branch, passes `allowed` |
