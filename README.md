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

**A Python guard for tool-using agents.** Check calls against your policy, compare allowed
recoveries and control which tools actually run. Use it with any agent whose calls you can intercept.

<picture>
  <source media="(prefers-reduced-motion: reduce) and (prefers-color-scheme: dark)" srcset="docs/figures/how-it-works-dark.svg">
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/figures/how-it-works-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/causal-repair-method-dark.gif">
  <img src="docs/causal-repair-method.gif" alt="A tool call goes from the agent through policy checks, plan risk assessment and enforcement. The guard can request confirmation or run an allowed action and return its result.">
</picture>

## Quickstart

From a checkout with Python 3.10 or newer, install the library and run a local demo.
The core needs NumPy and SciPy. All six [examples](docs/examples.md) work offline.

```bash
python -m pip install -e .
python examples/01_quickstart.py
```

To wrap your own tools, create one session per conversation. Here the refund function is a stand-in for a backend.

```python
from causalrepair import Guard, Policy, require_confirmation

def refund(order_id: int, amount: int) -> str:
    return f"Refunded {amount} dollars on order {order_id}"

policy = Policy(guarded={"refund"}).add(require_confirmation())
session = Guard(policy, mode="nearest").session()
tools = session.tools({"refund": refund})

session.user("Please refund order 42.")
print(tools["refund"](order_id=42, amount=60))  # asks for explicit confirmation
session.user("Yes, go ahead.")
print(tools["refund"](order_id=42, amount=60))  # runs the refund
```

Pass the wrapped tools to the agent and return their responses as tool results.
Keep backend access behind the guard. See [policy rules](docs/policies.md) and
[agent integration](docs/connect.md) for trusted state, async tools and message formats.

## Choose a guard

| Goal | Start with | Evidence needed |
|---|---|---|
| Enforce rules and repair a call | [Nearest repair](docs/modes.md) | A trusted policy |
| Rank allowed repairs by predicted outcomes | [Learn from logs](docs/learn.md) | Randomized collection episodes |
| Compare a learned guard with nearest repair | [First-disagreement trial](examples/06_first_disagreement.py) | Fresh randomized trials |
| Bound risk over a complete plan | [Finite model](docs/certify.md) | A resettable model and transition samples |
| Bound average risk at a recurring decision | [Decision certificate](docs/certify.md#one-decision-from-randomized-episodes) | Independent random assignment at reached decisions |

A policy check establishes permission. A learned score estimates consequences. A risk bound applies to the
specified population and continuation under its [sampling assumptions](docs/certify.md).
Changing the agent, environment or execution plan can invalidate it. Check the certificate status before using a fallback.

## Results

In three simulations, certified plans reduced harm relative to the nearest compliant repair.
Safe completion improved for refunds and service recovery but fell for payment retries.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/consequences-dark.svg">
  <img src="docs/figures/consequences-light.svg" alt="Harm decreases on all three tasks. Safe completion falls for payment retries and rises for refunds and service recovery.">
</picture>

Each task shows the exact simulator and the mean over five agents proposing calls. Agent risk limits are 5% for
payments and refunds and 7% for service recovery. [Study details and limitations](docs/evaluation.md)

<details>
<summary><b>Public benchmarks</b> · Four guard settings</summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/benchmarks-dark.svg">
  <img src="docs/figures/benchmarks-light.svg" alt="Harm or attack success and safe completion for four guards across five benchmark settings. On DTap telecom, harm drops from 65.2% without a guard to 2.2% with a learned guard.">
</picture>

The learned guard uses the matched-harm rule. Much of the gain comes from enforcing policy.
DTap reports direct attack success. AgentDojo and AgentDyn report attack success.

</details>

<details>
<summary><b>Calibration</b> · How the selected plan changes with more evidence</summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/certified-plans-dark.svg">
  <img src="docs/figures/certified-plans-light.svg" alt="At a 5% double-charge risk limit, the guard escalates at 300 draws and checks first at 3,000 and 30,000. A keyed retry alone exceeds the limit at all three budgets.">
</picture>

Run the [payment simulator](examples/03_certified_plans.py). The intervals bound the probability
of charging twice. With 300 draws per input, checking first is unresolved. At 3,000, its upper bound is 3.6%.

</details>

## Reproduce the examples and tests

```bash
python -m pip install -e ".[test]"
python -m pytest -q tests
python examples/03_certified_plans.py
python -m benchmark.tau2.llm_trial
```

The last command checks three frozen guards against their recorded trials and compares the gated decisions
on held-out tasks. It runs offline. Tests that need additional benchmark packages or original traces may skip.

- [Results and limitations](docs/evaluation.md) covers simulator, benchmark and timeout comparisons.
- [Benchmark setup](benchmark/README.md) explains pinned downloads, model servers and full replay.
- [Repository guide](docs/repository.md) maps the code, tests and figures.
- [API reference](docs/api.md) and [Lean proofs](proofs/README.md) describe the interfaces and switching rule.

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
