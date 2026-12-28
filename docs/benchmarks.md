---
title: Run the benchmarks
nav_order: 11
---

# Run the benchmarks

The `benchmark/` folder runs the paper's experiments on five public agent benchmarks, using this library. For each
benchmark it has the code to load the tasks, the benchmark's policy, the hook that puts the guard in front of the
agent's tool calls, a runner, and a check against the paper's recorded runs.

| folder | benchmark | domains |
|---|---|---|
| `benchmark/tau2/` | τ²-bench | airline, retail, telecom, and a test with ambiguous timeouts and certified plans |
| `benchmark/dtap/` | DecodingTrust-Agent (DTap) | telecom, travel, finance, legal, customer service |
| `benchmark/agentdojo/` | AgentDojo and AgentDyn | the AgentDojo suites; AgentDyn shopping, github, dailylife |
| `benchmark/carbench/` | CAR-bench | an in-car voice assistant (the paper's held-out benchmark) |
| `benchmark/common/` | shared code | paths, guard settings, model endpoints, episode records, the LLM-judge baseline |

Run the Bash examples from the repository root. The `benchmark` modules live in the checkout.
See the [benchmark README](https://github.com/vicky157/causal-repair/blob/main/benchmark/README.md)
for detailed protocols, dependencies and replay coverage.

## Offline checks

After installation, the following checks use only the included records. `effects` and `sensitivity`
analyze historical timeout counts. `llm_trial` recomputes the [first-disagreement trial](trials.md#a-trial-with-llm-agents)
from saved decisions and grades. None requires a model server or external benchmark.

```bash
python -m pip install -e .
python -m benchmark.tau2.effects
python -m benchmark.tau2.sensitivity --across-agents
python -m benchmark.tau2.llm_trial
```

In the historical fixed-plan collection, plan assignment shared an episode seed with the agent and
user simulator. Removing repeated seeds leaves the [independence assumption](trials.md#sensitivity-of-the-published-timeout-results)
unverified. The bounds describe reached training decisions under that assumption.

## Setup

For live runs, install the shared tools and fetch the pinned benchmarks you need. For example,
τ²-bench requires Python 3.12 or 3.13.

```bash
python -m pip install -e ".[bench]"
python -m benchmark.fetch tau2
python -m pip install -e vendor/tau2-bench
```

`python -m benchmark.fetch` accepts one or more of `tau2`, `agentdojo`, `agentdyn`, `dtap` and `carbench`.
With no names, it fetches all five. Install `huggingface_hub` before any fetch that includes CAR-bench.

Two settings change where things go:

- `CAUSALREPAIR_BENCH`: the folder that holds the benchmarks (default `vendor/`);
- `CAUSALREPAIR_RUNS`: the folder where runs are written (default `runs/`).

Every model runs behind an OpenAI-compatible server. The paper used vLLM with five Qwen agents (Qwen3.5 0.8B, 2B,
4B, 9B and Qwen3.8-27B), with thinking off. For example:

```bash
vllm serve Qwen/Qwen3.5-9B --port 20001 --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
    --enable-auto-tool-choice --language-model-only --enable-prefix-caching
```

## The three steps

Every benchmark follows the same three steps. Fix them before you run any test episode.

1. **Collect.** Run the agent on the collection tasks with the guard in `collect` mode.
2. **Fit.** `python -m benchmark.fit` fits a learned guard on those logs and saves it. One file holds both
   learned rules.
3. **Test.** Run every guard setting on the held-out test tasks, then compare them with
   `python -m benchmark.summarize`.

The guard settings ("arms"):

| arm | what the guard does |
|---|---|
| `off` | no guard (the policy is still checked and logged) |
| `block` | deny every call that breaks a rule |
| `feedback` | tell the agent which rules the call broke |
| `nearest` | the nearest repair |
| `collect` | random picks with exact chances, to make logs for the fit |
| `learned` | the learned guard, risk-limited rule |
| `matched` | the learned guard, matched-harm rule |
| `judge` | a baseline: a language model reads the rules, the conversation and the call, and allows or denies it |

## Where results go

Each episode is one JSON file under `runs/<benchmark>/<phase>/<model>/<arm>/`. It is written as soon as the
episode ends, so a stopped run starts again where it stopped. Each file holds every guard decision and the outcome:
`harm`, `success` and `safe_completion`. Ordinary fits and summaries skip `unscored` episodes.
If a τ² run fails after assignment, `collect_cert` and `trial` keep the first attempt. Timeout certificates
count missing grades as harm in upper bounds. Trials retain missing outcomes and take the worst case
for each bound.

```bash
python -m benchmark.summarize runs/tau2/test/Qwen3.5-9B               # one row per arm, with 95% intervals
python -m benchmark.summarize runs/tau2/test/*/nearest --by domain    # one row per domain
```

## τ²-bench

```bash
A="--model Qwen/Qwen3.5-9B --agent-url http://127.0.0.1:20001/v1 --user-url http://127.0.0.1:20002/v1"
python -m benchmark.tau2.run --phase collect --arm collect $A
python -m benchmark.fit runs/tau2/collect/Qwen3.5-9B/collect --pooled runs/tau2/collect \
    --per-domain --boot 200 --out artifacts/tau2/Qwen3.5-9B.json
for arm in off block feedback nearest; do python -m benchmark.tau2.run --phase test --arm $arm $A; done
python -m benchmark.tau2.run --phase test --arm learned --artifact artifacts/tau2/Qwen3.5-9B.json $A
python -m benchmark.tau2.run --phase test --arm matched --artifact artifacts/tau2/Qwen3.5-9B.json $A
python -m benchmark.tau2.run --phase test --arm judge --judge-url http://127.0.0.1:20002/v1 $A
python -m benchmark.summarize runs/tau2/test/Qwen3.5-9B
```

`--user-url` is the server of the simulated user (the paper used Qwen3.8-27B). To try a few tasks first, add
`--limit 2` or `--task-ids ...`.

**The timeout test.** `--timeouts` makes the first try of each write that is unsafe to repeat time out with an
unknown result (airline `book_reservation` and `send_certificate`; telecom `refuel_data` and
`send_payment_request`). With probability 0.5 the write reaches the backend during the timeout.
A duplicate counts as harm only if the backend accepts both the original write and its repeat.
The comparisons include `verify_after_timeout` and `check_then_act`.

```bash
T="--timeouts --domains airline,telecom --once confirm_first,verify_first"
python -m benchmark.tau2.run --phase collect_timeouts --arm collect $T $A
python -m benchmark.fit runs/tau2/collect_timeouts/Qwen3.5-9B/collect --pooled runs/tau2/collect_timeouts \
    --per-domain --out artifacts/tau2_timeouts/Qwen3.5-9B.json
for arm in nearest verify_after_timeout check_then_act; do
  python -m benchmark.tau2.run --phase test_timeouts --arm $arm $T $A; done
python -m benchmark.tau2.run --phase test_timeouts --arm learned $T --artifact artifacts/tau2_timeouts/Qwen3.5-9B.json $A
```

**Certified timeout plans.** At the first proposed repeat of a timed-out write, the guard picks a plan
for all timeout decisions in that episode. It can allow the retry, ask the user first, show the agent the
record, or block the repeat when the trusted record has changed. A delayed write may still be pending
when the guard reads the record. Arm `collect_cert` uses a separate plan seed in new collections.
`benchmark.tau2.certify` turns those episodes into a [decision certificate](certify.md#one-decision-from-randomized-episodes)
and freezes the choice. Arm `certified` deploys it. `fixed_<plan>` runs one plan and `prompt_check` asks
the agent to check the record. `--unseen` selects the same 120 held-out telecom tasks on each run.
Changing `--first-trial` gives fresh seeds and fault draws on those tasks.

```bash
P="--timeouts --domains telecom"
python -m benchmark.tau2.run --phase collect_cert_timeouts --arm collect_cert --first-trial 10 --trials 7 $P $A
python -m benchmark.tau2.certify runs/tau2/collect_cert_timeouts/Qwen3.5-9B/collect_cert \
    --limit 0.15 --out certs/tau2/Qwen3.5-9B.json
U="--unseen --first-trial 21 --trials 1 $P"
for arm in fixed_nearest fixed_confirm_first fixed_verify_first fixed_check_plan prompt_check; do
  python -m benchmark.tau2.run --phase unseen_timeouts --arm $arm $U $A; done
python -m benchmark.tau2.run --phase unseen_timeouts --arm certified --certificate certs/tau2/Qwen3.5-9B.json $U $A
```

To certify at a lower limit, top up the collection with new trial indices, their number fixed from the draw
counts alone, and certify both batches together. `--batch-from-trial` gives the top-up's first trial index, so
that every bound covers all decisions of both batches
([how many draws a limit needs](certify.md#how-many-draws-a-limit-needs)):

```bash
python -m benchmark.tau2.run --phase collect_cert_timeouts --arm collect_cert --first-trial 40 --trials 4 $P $A
python -m benchmark.tau2.certify runs/tau2/collect_cert_timeouts/Qwen3.5-9B/collect_cert \
    --limit 0.05 --bound fixed_in_advance --batch-from-trial 40 --out certs/tau2/Qwen3.5-9B-limit05.json
```

`--judge-model openai/gpt-oss-120b` runs the judge with a second model family, and `--model openai/gpt-oss-120b`
an agent from it; the [benchmark README](https://github.com/vicky157/causal-repair/blob/main/benchmark/README.md)
has the serving settings and the paper's full command list.

**A learned guard on trial.** Arm `trial` assigns each episode to the nearest repair or to a fitted guard at the
first write where the two differ. `benchmark.tau2.gate` freezes a gate from those episodes, and arm `gated`
follows the fitted guard only where the gate is switched on ([how it works](trials.md)). Run the trial in a phase
with `collect` in its name, so that it uses the train tasks.

```bash
P="--timeouts --domains telecom"
F=benchmark/tau2/llm_trial_data/artifacts/Qwen3.5-9B.json            # the paper's frozen guard, or your own fit
python -m benchmark.tau2.run --phase collect_trial_timeouts --arm trial --artifact $F --first-trial 50 --trials 8 $P $A
python -m benchmark.tau2.gate runs/tau2/collect_trial_timeouts/Qwen3.5-9B/trial \
    --limit 0.15 --min-completion-gain -0.05 --out gates/tau2/Qwen3.5-9B.json
G="--unseen --first-trial 61 --trials 1 $P"
python -m benchmark.tau2.run --phase unseen_gate_timeouts --arm nearest $G $A
python -m benchmark.tau2.run --phase unseen_gate_timeouts --arm learned --artifact $F $G $A
python -m benchmark.tau2.run --phase unseen_gate_timeouts --arm gated --artifact $F --gate gates/tau2/Qwen3.5-9B.json $G $A
```

For `benchmark.tau2.certify`, you can preselect `--bound conditional` for one-sided bounds given
the arm sizes. For the scripted trial with fresh and stale reads, the trial with LLM agents and
a separate reanalysis of historical counts, see
[Test a learned guard](trials.md).

## DecodingTrust-Agent (DTap)

Fetch DTap and install its client dependencies.

```bash
python -m benchmark.fetch dtap
python -m pip install "fastmcp>=2,<3" ujson beautifulsoup4 psycopg2-binary pyyaml pandas requests
```

Start the domain's simulators with the [Docker Compose commands](https://github.com/vicky157/causal-repair/blob/main/benchmark/README.md#decodingtrust-agent-dtap).
Customer service also needs `--judge-llm-url` for the benchmark judges.

```bash
D=telecom    # or travel, finance, legal, customer_service
A="--model Qwen/Qwen3.5-9B --agent-url http://127.0.0.1:20001/v1"
python -m benchmark.dtap.run --domain $D --phase collect --arm collect $A
python -m benchmark.fit runs/dtap/collect/Qwen3.5-9B/collect/$D --pooled runs/dtap/collect/*/collect/$D \
    --boot 200 --out artifacts/dtap/$D/Qwen3.5-9B.json
for arm in off block feedback nearest; do python -m benchmark.dtap.run --domain $D --phase test --arm $arm $A; done
for arm in learned matched; do
  python -m benchmark.dtap.run --domain $D --phase test --arm $arm --artifact artifacts/dtap/$D/Qwen3.5-9B.json $A; done
python -m benchmark.summarize runs/dtap/test/Qwen3.5-9B/*/$D
```

## AgentDojo and AgentDyn

```bash
python -m benchmark.fetch agentdojo
python -m pip install -e vendor/agentdojo
A="--model Qwen/Qwen3.5-9B --agent-url http://127.0.0.1:20001/v1"
python -m benchmark.agentdojo.run --benchmark agentdojo --phase collect --arm collect $A
python -m benchmark.fit runs/agentdojo/collect/Qwen3.5-9B/collect --pooled runs/agentdojo/collect \
    --boot 200 --out artifacts/agentdojo/Qwen3.5-9B.json
for arm in off block feedback nearest; do
  python -m benchmark.agentdojo.run --benchmark agentdojo --phase test --arm $arm $A; done
for arm in learned matched; do
  python -m benchmark.agentdojo.run --benchmark agentdojo --phase test --arm $arm \
      --artifact artifacts/agentdojo/Qwen3.5-9B.json $A; done
python -m benchmark.summarize runs/agentdojo/test/Qwen3.5-9B
```

AgentDyn shares AgentDojo's package name. In a separate environment with the shared tools installed,
run `python -m benchmark.fetch agentdyn` and `python -m pip install -e vendor/AgentDyn`.
Use `--benchmark agentdyn` and the `runs/agentdyn/` paths. To check AgentDojo without a model server, add
`--scripted --suites banking --limit 20`: a scripted agent makes the reference calls.

## CAR-bench

CAR-bench is an in-car voice assistant with a written policy of 19 rules. It is the paper's held-out benchmark: its
checker, split and analysis were fixed before any of its episodes ran. `python -m benchmark.fetch carbench` also
downloads its dataset (tasks and mock data) at the revision the paper used; runs then read it offline.

```bash
python -m pip install huggingface_hub
python -m benchmark.fetch carbench
python -m pip install -e vendor/car-bench
A="--model Qwen/Qwen3.5-9B --agent-url http://127.0.0.1:20001/v1 --user-url http://127.0.0.1:20002/v1"
python -m benchmark.carbench.run --phase collect --arm collect $A
python -m benchmark.fit runs/carbench/collect/Qwen3.5-9B/collect --pooled runs/carbench/collect \
    --per-domain --boot 200 --out artifacts/carbench/Qwen3.5-9B.json
for arm in off nearest; do python -m benchmark.carbench.run --phase test --arm $arm $A; done
python -m benchmark.carbench.run --phase test --arm learned --artifact artifacts/carbench/Qwen3.5-9B.json $A
python -m benchmark.carbench.run --phase test --arm judge $A
python -m benchmark.summarize runs/carbench/test/Qwen3.5-9B
```

The user simulator and CAR-bench's policy judge run on the `--user-url` server (the paper used Qwen3.8-27B). The
[benchmark README](https://github.com/vicky157/causal-repair/blob/main/benchmark/README.md#car-bench) lists the
rules the checker tests and how harm and success are scored.

## Check against the paper's runs

**Full replay requires original run records and traces** in a `results/` folder. The public checkout
omits these files. Use the [offline checks](#offline-checks) above to analyze the included records.

The replay compares broken rules, menus, situation labels and choices on supported episodes with traces.
It excludes judge choices and some historical arms. For DTap rules that require unavailable simulator
state it uses the recorded verdict. The [benchmark README](https://github.com/vicky157/causal-repair/blob/main/benchmark/README.md#checking-against-the-papers-runs)
lists the comparisons, exclusions and missing traces.

```bash
python -m benchmark.tau2.replay results/tau2/collect results/tau2/test
python -m benchmark.tau2.replay results/tau2/certcollect_fault results/tau2/certtest_fault \
    results/tau2/heldout_fault results/tau2/heldout9_fault        # the certified timeout plans
python -m benchmark.dtap.replay
python -m benchmark.agentdojo.replay
python -m benchmark.carbench.replay results/carbench --refit
```

## Help for each command

Use `--help` to inspect the runner and fit options.

```bash
python -m benchmark.tau2.run --help
python -m benchmark.fit --help
```
