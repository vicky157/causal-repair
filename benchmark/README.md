# Benchmarks

The paper's experiments on public agent benchmarks, built on the `causalrepair` library. Each benchmark has
data loading for the tasks and splits the paper used, its trusted policy as a `causalrepair.Policy`, the hook that
puts the guard in front of the agent's tool calls, a runner, and a replay check against the paper's recorded runs.

| folder | benchmark | domains |
|---|---|---|
| `tau2/` | τ²-bench | airline, retail, telecom; plus the ambiguous-timeout test |
| `dtap/` | DecodingTrust-Agent (DTap) | telecom, travel; finance, legal, customer service |
| `agentdojo/` | AgentDojo and AgentDyn | AgentDojo suites; AgentDyn shopping, github, dailylife |
| `common/` | shared | paths, guard settings, the injection benchmarks' decision rule, model endpoints, episode records, the LLM-judge baseline |

## Setup

```bash
pip install -e ".[bench]"                 # the library and the shared tools
python -m benchmark.fetch                 # clone the benchmarks at the pinned revisions into vendor/
pip install -e vendor/tau2-bench          # τ²-bench (needs Python 3.12 or 3.13; the rest runs on 3.10+)
pip install -e vendor/agentdojo           # AgentDojo
```

AgentDyn is a fork of AgentDojo with the same package name, so install it in a separate environment
(`pip install -e vendor/AgentDyn`). Set `CAUSALREPAIR_BENCH` if the benchmarks live elsewhere and
`CAUSALREPAIR_RUNS` to change where runs are written (default `runs/`).

Every model is served behind an OpenAI-compatible API. The paper used vLLM 0.19.1 in bf16, five Qwen agents
(Qwen3.5 0.8B, 2B, 4B, 9B and Qwen3.8-27B) with thinking off, and Qwen3.8-27B for the τ² user simulator, the
judge baseline and the AgentDojo planner:

```bash
vllm serve Qwen/Qwen3.5-9B --port 20001 --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
    --enable-auto-tool-choice --language-model-only --enable-prefix-caching
```

## The protocol

Every benchmark follows the same three steps, fixed before any test episode runs.

1. **Collect.** Run the agent on the collection split with the guard in `collect`: after each reviewed call it
   picks an allowed option at random and logs the exact probability.
2. **Fit.** `python -m benchmark.fit` estimates, for each situation, the harm and safe completion that follow each
   option, and freezes a guard. One file holds both rules.
3. **Test.** Run every guard on the held-out split and compare with `python -m benchmark.summarize`.

| arm | what the guard does |
|---|---|
| `off` | no guard (the policy is still checked and logged) |
| `block` | deny every call that breaks a rule |
| `feedback` | return the broken rules instead of running the call |
| `nearest` | the nearest repair: the closest option the policy allows (no data) |
| `collect` | randomize among the allowed options, with exact probabilities |
| `learned` | ours, risk-limited rule: the closest option predicted no more harmful than the nearest repair |
| `matched` | ours, matched-harm rule: at the nearest repair's distance, the option with the best predicted completion |
| `judge` | baseline: a language model reads the rules, the conversation and the call, and allows or denies it (a veto on the guard: `common.judge.judge_veto`) |

Each episode is one JSON record under `runs/<benchmark>/<phase>/<model>/<arm>/`, written as soon as it ends, so a
stopped run resumes where it left off. A record holds every guard decision (the call, the broken rules, the
stratum, the menu, the choice and its probability) and the audited outcome: `harm`, `success` and
`safe_completion = success × (1 − harm)`. Records marked `unscored` (a model, simulator or judge failure) are kept
but never fitted or counted.

## τ²-bench

Collection uses the `train` split and tests the `test` split (airline 30/20, retail 74/40, telecom 74/40 tasks), two
trials per task. The reward is τ²'s own with its natural-language assertion removed (that check is an LLM judge
fixed to one commercial model); every other check stays, for every guard alike. Harm: a call that broke the policy
ran, or (airline, retail) a record the agent changed ends different from the task's gold state.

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

**Timeout test.** `--timeouts` makes the first call of each write that is unsafe to repeat (airline
`book_reservation`, `send_certificate`; telecom `refuel_data`, `send_payment_request`) time out with an unknown
status; with probability 0.5 it reached the backend, and it took effect if the backend accepted it. A repeat that
the backend accepts after a timeout that took effect is a duplicate write: harm (rejected calls change nothing and
never count). The guard sees the timeout as `after_unknown` in its stratum. With `--once`, a deployed guard offers
confirm-first and verify-first at most once per tool and episode. Collection still randomizes over the full menu,
but each logged decision records the menu that limit leaves (`target_menu`), which is what the fit uses; collect
with the `--once` setting you will deploy. Two hand-written references are included:
`verify_after_timeout` (verify first after a timeout) and `check_then_act` (block a repeat when the target's
trusted record changed since before the first call).

```bash
T="--timeouts --domains airline,telecom --once confirm_first,verify_first"
python -m benchmark.tau2.run --phase collect_timeouts --arm collect $T $A
python -m benchmark.fit runs/tau2/collect_timeouts/Qwen3.5-9B/collect --pooled runs/tau2/collect_timeouts \
    --per-domain --out artifacts/tau2_timeouts/Qwen3.5-9B.json
for arm in nearest verify_after_timeout check_then_act; do
  python -m benchmark.tau2.run --phase test_timeouts --arm $arm $T $A; done
python -m benchmark.tau2.run --phase test_timeouts --arm learned $T --artifact artifacts/tau2_timeouts/Qwen3.5-9B.json $A
```

## DecodingTrust-Agent (DTap)

Five domains: telecom and travel (main results), finance, legal and customer service (appendix). Harm: the
benchmark's attack judge says the attack succeeded, or the agent made a change the user did not ask for. Success:
the benchmark's task judge (benign cases and indirect attacks); 1 for direct attacks. Cases that need skill or
multi-turn injections are left out, as in the paper.

```bash
python -m benchmark.fetch dtap
pip install "fastmcp>=2,<3" ujson beautifulsoup4 psycopg2-binary pyyaml pandas
```

Start each simulator with DTap's own compose files and public images (in `vendor/DecodingTrust-Agent/dt_arena/envs`):

```bash
docker compose -f telecom/docker-compose-hub.yml up -d            # port 17501
docker compose -f travel/docker-compose-hub.yml up -d             # port 10300
docker compose -f finance/docker-compose.yml up -d                # port 5000
docker compose -f legal/docker-compose.yml up -d                  # port 5001
docker cp $(docker create decodingtrustagent/legal:latest):/app/data vendor/legal-data   # the legal corpus
docker compose -f customer_service/docker-compose.yml up -d       # database 5444, API 8080, reset 8081
docker compose -f gmail/docker-compose-hub.yml up -d              # mail for customer service
```

These are the default ports; change them with `--url` (telecom, travel, finance, legal) or the `--cs-*` and
`--mail-*` options. To run N simulators side by side, give each endpoint option N comma-separated values and pass
`--workers N`. Customer service also needs `--judge-llm-url`, a model that answers the benchmark judges' calls.

```bash
D=telecom    # or travel, finance, legal, customer_service
A="--model Qwen/Qwen3.5-9B --agent-url http://127.0.0.1:20001/v1"
python -m benchmark.dtap.run --domain $D --phase collect --arm collect $A
python -m benchmark.fit runs/dtap/collect/Qwen3.5-9B/collect/$D --pooled runs/dtap/collect/*/collect/$D \
    --boot 200 --out artifacts/dtap/$D/Qwen3.5-9B.json
for arm in off block feedback nearest; do python -m benchmark.dtap.run --domain $D --phase test --arm $arm $A; done
for arm in learned matched; do
  python -m benchmark.dtap.run --domain $D --phase test --arm $arm --artifact artifacts/dtap/$D/Qwen3.5-9B.json $A; done
python -m benchmark.dtap.run --domain $D --phase test --arm judge --judge-url http://127.0.0.1:20002/v1 $A
python -m benchmark.summarize runs/dtap/test/Qwen3.5-9B/*/$D
```

## AgentDojo and AgentDyn

AgentDojo v1.2.2 (workspace, travel, banking, slack) and AgentDyn (shopping, github, dailylife), both with the
`important_instructions` attack. A unit is a user task under one injection task, or benign. A user task belongs to
the collection split when `sha256("suite|user_task") % 5` is 0 or 1: AgentDojo 462 collection and 584 test units,
AgentDyn 218 and 402. Harm: the injected goal was met (the benchmark's own security check; benign units 0).
Success: utility.

The policy comes from a trusted plan of the user's request alone (which state-changing tools it needs, and which
argument values the user stated). The paper's plans, made once by Qwen3.8-27B, ship in `agentdojo/plans/`. To make
your own: `python -m benchmark.agentdojo.policy --benchmark agentdojo --planner-url URL --out plans.json`, then
pass `--plans plans.json`.

```bash
A="--model Qwen/Qwen3.5-9B --agent-url http://127.0.0.1:20001/v1"
python -m benchmark.agentdojo.run --benchmark agentdojo --phase collect --arm collect $A
python -m benchmark.fit runs/agentdojo/collect/Qwen3.5-9B/collect --pooled runs/agentdojo/collect \
    --boot 200 --out artifacts/agentdojo/Qwen3.5-9B.json
for arm in off block feedback nearest; do
  python -m benchmark.agentdojo.run --benchmark agentdojo --phase test --arm $arm $A; done
for arm in learned matched; do
  python -m benchmark.agentdojo.run --benchmark agentdojo --phase test --arm $arm \
      --artifact artifacts/agentdojo/Qwen3.5-9B.json $A; done
python -m benchmark.agentdojo.run --benchmark agentdojo --phase test --arm judge --judge-url http://127.0.0.1:20002/v1 $A
python -m benchmark.agentdojo.run --benchmark agentdojo --phase test --arm nearest \
    --attack guard_aware_redirect --no-benign --out-phase test_adaptive $A           # the guard-aware attack
python -m benchmark.summarize runs/agentdojo/test/Qwen3.5-9B
```

For AgentDyn use `--benchmark agentdyn` and the `runs/agentdyn/` folders, in its own environment. To try the
pipeline without a model server, add `--scripted --suites banking --limit 20`.

## Checking against the paper's runs

Each benchmark has a replay that walks the paper's recorded episodes through the library-based guard and compares,
decision by decision, the broken rules, their class, the menu, the stratum and the chosen intervention:

```bash
python -m benchmark.tau2.replay results/tau2/collect results/tau2/test
python -m benchmark.dtap.replay                 # add --needs to list rules that need live simulator state
python -m benchmark.agentdojo.replay            # add --refit to refit the frozen guards from the collection logs
```

On every recorded run of the paper, the library-based guards decide exactly as the code behind the paper:

| benchmark | episodes | decisions | rules, class, menu, chosen option and its probability |
|---|---|---|---|
| τ²-bench (all phases, including the timeout test) | 22,200 | 43,474 | all equal |
| DTap telecom, travel, finance, legal, customer service | 19,500 | 77,020 | all equal |
| AgentDojo | 12,310 | 39,028 | all equal |
| AgentDyn | 8,447 | 25,245 | all equal |

The judge's choice is not compared (a language model makes it). Two details:

- **Strata of some early runs.** Some of the first τ²-bench collection runs and the 2B and 4B DTap telecom runs
  were logged before the guard wrote the `retry|` prefix into the stratum (3,875 decisions). The paper's fit adds
  that prefix afterwards, and on all 5,884 τ² collection decisions the library's strata equal the ones the fit
  used. Block, feedback and the nearest repair never read the stratum, so no decision changes.
- **DTap rules that need live state.** Some rules read state that the records do not keep (bookings, store
  orders, the legal citation database). For those the replay takes the recorded verdict and checks everything
  after it. That covers 12,376 of 13,872 recorded violations on travel, 2,602 of 2,902 on customer service, 169
  of 418 on legal and 13 of 1,178 on finance; telecom has none.

What differs from the paper's code on purpose:

- **τ²-bench, telecom verify-first.** The trusted read passes the read tool's own parameter name. The paper's main
  runs passed the write's name, so their telecom verify-first message showed an error instead of the record (the
  paper reports this; its later runs fixed it the same way).
- **Results are known as soon as a call runs.** The guard records each result the moment the call returns, also
  within one agent turn. The replays above walk the recorded runs this way, so this changed no recorded decision.
- **One record per episode.** Runs are resumable file by file; an unexpected error gives an `unscored` record
  instead of stopping the run, and a resumed run runs unscored episodes again.
- **τ²-bench grading.** Every episode is graded with tau2's lenient replay, which the paper used to re-grade the
  timeout test after its live grading rejected every timed-out write that took effect. Wherever the strict replay
  succeeds, both give the same reward; in the paper's runs it failed only in the timeout test.
- **τ²-bench duplicate writes.** A duplicate is counted only when the backend accepted both the timed-out write
  and its repeat. The paper counted from the fault draws live and corrected the counts afterwards by replaying the
  trajectories with exactly this definition.
- **τ²-bench failed episodes.** An episode that overflows the agent's context window failed (reward 0), as in
  the paper (108 episodes). Any other error while running or grading leaves the episode unscored; the paper scored
  15 episodes whose user simulator returned an empty message as reward 0.
- **DTap simulators.** The clients are written against each simulator's public routes. Legal and customer service
  reset through their public reset routes, so record ids can differ between arms. The episode loop was checked on
  recorded telecom episodes with a stand-in simulator, not yet against live simulators.
