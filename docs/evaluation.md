---
title: Results and limitations
nav_order: 11.5
---

# What the experiments measure

The public checkout includes the examples, frozen trial inputs and summaries for the analyses below.
Full benchmark replay needs the original traces. See [Run the benchmarks](benchmarks.md) for the distinction.

## Payment recovery

In the payment simulator the first charge can succeed before the agent sees a timeout.
A keyed retry can still duplicate it. Checking the record first adds a step and lowers that risk.

![At a 5% double-charge risk limit, the guard escalates at 300 draws and checks first at 3,000 and 30,000. A keyed retry alone exceeds the limit at all three budgets.](figures/certified-plans-light.svg)

Run `python examples/03_certified_plans.py`. With 300 draws per input, the upper bound for checking
first is 7.3%, above the 5% limit. That leaves the plan **unresolved** and the guard escalates.
With 3,000 draws, the interval is 1.7–3.6% and the guard selects the check. The keyed retry alone
has an interval of 10.2–14.2%. Here even its lower end exceeds the limit.

## Simulated consequences

![Harm decreases on all three tasks. Safe completion falls for payment retries and rises for refunds and service recovery.](figures/consequences-light.svg)

Across 1,500 simulated instances at three risk limits, the mean harm probability fell from 0.227
under nearest repair to 0.014 under closest certified selection. At 3,000 draws per input, plug-in
selection chose 72 plans above the limit across 4,500 decisions. Joint certification chose none,
at a cost of 2.39 percentage points of safe completion. These are counts of choices whose true
risks exceeded the limit. A single execution can still cause harm below the limit.

## Public benchmarks

![Harm or attack success and safe completion for four guards across five benchmark settings. On DTap telecom, harm drops from 65.2% without a guard to 2.2% with a learned guard.](figures/benchmarks-light.svg)

The plot covers four benchmarks, with DTap shown separately for telecom and travel.
The strongest gains came from enforcing policy. Learning a ranking often added little to nearest repair.
On τ²-bench, the initial 0.03 safe-completion gain over nearest repair fell to 0.003 on a rerun.
The result also depends on how the checker interprets confirmation. CAR-bench, a separate in-car
assistant evaluation, is documented in the [benchmark guide](benchmarks.md).

## Historical telecom timeouts

When a timed-out write settled before the read, one fixed check performed about as well as choosing
an option for each agent. Each policy ran on the same 120 held-out tasks for five Qwen agents.

| Policy | Episodes with harm | Safe completions |
|---|---:|---:|
| Blind retry | 218/600 | 266/600 |
| Show the record | 0/600 | 407/600 |
| Check and enforce | 0/600 | 449/600 |
| Selected per agent | 1/600 | 450/600 |

The agents reacted differently. In a retrospective trace audit, Qwen3.8-27B requested a read
after 77 of 85 timeouts and repeated 1 of 41 applied writes. The four smaller Qwen agents
repeated 217 of 222 applied writes. In the subsequent test, gpt-oss-120b read first in 5 of 96 cases and
repeated 44 of 45 applied writes. These observations describe these agents and this fault model.

**Scope of the bounds.** The historical guard and simulator shared a seed. Keeping one episode
per seed removes repeated draws but leaves independence from potential outcomes unverified.
Treat the [training calculations](certify.md#several-agents) as conditional on that assumption.
The held-out counts above are empirical outcomes. A delayed write may still be pending at the read.

## Offline checks

```bash
python -m benchmark.tau2.effects
python -m benchmark.tau2.sensitivity
python -m benchmark.tau2.llm_trial
```

The first two commands use counts to check the historical timeout analyses. The third reproduces a
[separate trial](trials.md#a-trial-with-llm-agents) with three agents, 592 training episodes each
and 360 held-out episodes per arm. The gate switched to the learned guard only in selected groups.
Harm fell from 0.486 for nearest repair to 0.089 for the gated guard, and safe completion rose from
0.394 to 0.747. The unrestricted learned guard had lower observed harm than the gated guard.
The included records support these computations without rerunning the agents.
