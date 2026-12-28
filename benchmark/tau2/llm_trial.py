"""The first-disagreement trial with LLM agents, recomputed from its released episodes (docs/trials.md).

    python -m benchmark.tau2.llm_trial

For three Qwen agents (0.8B, 4B, 9B), the fitted guard differed from nearest repair on telecom calls.
Each trial used 592 episodes on 74 training tasks to freeze a gate. The test reused the 120 held-out
telecom tasks from earlier timeout experiments with fresh fault draws at trial index 61. Each agent ran
with the gated guard, the learned guard everywhere and nearest repair.
This module needs only ``causalrepair`` and the files in ``llm_trial_data/``:

    artifacts/<agent>.json   the learned guards on trial, frozen before it (each gate names its SHA-256)
    trial/<agent>.jsonl      every trial episode: its id (domain|task|trial), the two guards' choices at each write,
                             the draw at their first difference, and the graded outcome (null if ungraded)
    gates.json               the gate frozen from each trial, before the test ran
    test_units.jsonl         every test episode: agent, arm, task, harm, safe completion, and for the gated arm the
                             group of its first difference and the guard it followed from there

It recomputes each trial's certificate with :func:`causalrepair.trial_certificate` and compares the gate it gives
with the frozen one, then the test's harm and safe completion with paired differences (equal weight per episode;
95% bootstrap over tasks, drawn jointly for the three agents; 2,000 draws, seed 0; Holm over the two primary tests).

The episodes ran with the paper's research code. Arms trial and gated of ``benchmark.tau2.run`` follow the same
rule with this library, from these artifacts, but draw each assignment from another random stream: a rerun
reproduces the design, not these draws.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from causalrepair import Artifact, TrialCertificate, trial_certificate

DATA = Path(__file__).with_name("llm_trial_data")
AGENTS = ("Qwen3.5-0.8B", "Qwen3.5-4B", "Qwen3.5-9B")
ARMS = ("nearest", "learned", "gated")
OUTCOMES = ("harm", "safe_completion")


def gates() -> dict:
    """The frozen gate of every agent, with the settings of its certificate."""
    return json.loads((DATA / "gates.json").read_text())


def artifact(agent: str) -> Artifact:
    """The learned guard on trial. Raises if the file is not the one the gate names."""
    path = DATA / gates()[agent]["artifact"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != gates()[agent]["artifact_sha256"]:
        raise ValueError(f"{path} is not the artifact the gate of {agent} was frozen for")
    return Artifact.load(path)


def trial_episodes(agent: str) -> list[dict]:
    """One agent's trial episodes, in the form :func:`causalrepair.trial_certificate` reads."""
    return [json.loads(line) for line in (DATA / "trial" / f"{agent}.jsonl").read_text().splitlines()]


def certificate(agent: str) -> TrialCertificate:
    """The trial certificate, with the settings its gate was frozen under."""
    g = gates()[agent]
    return trial_certificate(trial_episodes(agent), limit=g["limit"], beta=g["beta"],
                             min_reduction=g["min_reduction"], min_completion_gain=g["min_completion_gain"])


def test_units() -> dict:
    """{(agent, arm): {task: episode}} for the test on held-out tasks."""
    units: dict = defaultdict(dict)
    for line in (DATA / "test_units.jsonl").read_text().splitlines():
        e = json.loads(line)
        units[e["agent"], e["arm"]][e["task"]] = e
    return dict(units)


def levels(units: dict, agents=AGENTS) -> dict:
    """Mean harm and safe completion of every arm, with equal weight per episode."""
    out = {}
    for arm in ARMS:
        es = [e for a in agents for e in units[a, arm].values()]
        out[arm] = dict({k: sum(e[k] for e in es) / len(es) for k in OUTCOMES}, units=len(es))
    return out


def paired(units: dict, arm: str, ref: str, key: str, agents=AGENTS, draws: int = 2000, seed: int = 0) -> dict:
    """Mean of (arm - ref) over the shared episodes with a 95% bootstrap interval. Agents are fixed; tasks are
    resampled, each drawn once for all agents, since the agents ran the same tasks with the same timeouts."""
    tasks = sorted(set().union(*(set(units[a, arm]) & set(units[a, ref]) for a in agents)))
    pos = {t: k for k, t in enumerate(tasks)}
    s, n = np.zeros(len(tasks)), np.zeros(len(tasks))
    for a in agents:
        for t in sorted(set(units[a, arm]) & set(units[a, ref])):
            s[pos[t]] += units[a, arm][t][key] - units[a, ref][t][key]
            n[pos[t]] += 1
    idx = np.random.default_rng(seed).integers(0, len(tasks), (draws, len(tasks)))
    boots = s[idx].sum(1) / n[idx].sum(1)
    return dict(diff=float(s.sum() / n.sum()), lo=float(np.quantile(boots, 0.025)),
                hi=float(np.quantile(boots, 0.975)), units=int(n.sum()),
                p=float(min(1.0, 2 * min((boots <= 0).mean(), (boots >= 0).mean()))))


def holm(ps: dict, alpha: float = 0.05) -> dict:
    """Which hypotheses Holm's step-down rejects."""
    out, stop = {}, False
    for j, k in enumerate(sorted(ps, key=ps.get)):
        out[k] = (not stop) and ps[k] <= alpha / (len(ps) - j)
        stop = stop or not out[k]
    return out


def followed(units: dict, agents=AGENTS) -> dict:
    """What the gated guard did: test episodes by the guard it followed from its first difference."""
    out = {k: dict(units=0, harms=0) for k in ("learned", "nearest", "no difference")}
    for a in agents:
        for e in units[a, "gated"].values():
            c = out[{"candidate": "learned", "nearest": "nearest"}.get(e["followed"], "no difference")]
            c["units"] += 1
            c["harms"] += e["harm"]
    return out


def main() -> None:
    print("Trial on 74 training tasks (8 episodes per task per agent). U bounds the learned guard's harm in the group.")
    for a in AGENTS:
        g, cert, eps = gates()[a], certificate(a), trial_episodes(a)
        artifact(a)
        same = list(cert.gate.enabled) == g["enabled"]
        print(f"{a}: {cert.episodes} episodes, {cert.agreements} without a difference, "
              f"{sum(e['harm'] is None for e in eps)} ungraded, {sum(e['run_error'] for e in eps)} run errors, "
              f"{len(cert.comparisons)} groups")
        for s, c in cert.comparisons.items():
            fx = c.effects
            # Round displayed limits outward as in the trial table. Gate decisions use full precision.
            upper = math.ceil(c.learned.harm.upper * 1000) / 1000
            reduction = math.floor(fx.harm_reduction.lower * 1000) / 1000
            gain = math.floor(fx.completion_gain.lower * 1000) / 1000
            print(f"  {s:34s} nearest {c.nearest.harms:3d}/{c.nearest.draws:<3d} learned {c.learned.harms:3d}/"
                  f"{c.learned.draws:<3d} U {upper:.3f}  harm reduction >= {reduction:+.3f}  "
                  f"completion gain >= {gain:+.3f}  "
                  f"{'ON' if s in cert.gate.enabled else 'off'}")
        print(f"  gate {list(cert.gate.enabled)}: {'the frozen gate' if same else 'NOT the frozen gate ' + str(g['enabled'])}")
    units = test_units()
    print("\nTest on the same 120 held-out telecom tasks as earlier runs, with fresh faults "
          "(trial 61, three agents, 360 episodes per arm)")
    for arm, v in levels(units).items():
        print(f"  {arm:8s} harm {v['harm']:.3f}  safe completion {v['safe_completion']:.3f}")
    prim = {k: paired(units, "gated", "nearest", k) for k in OUTCOMES}
    rej = holm({k: v["p"] for k, v in prim.items()})
    for name, arm, ref in (("gated - nearest", "gated", "nearest"), ("gated - learned", "gated", "learned"),
                           ("learned - nearest", "learned", "nearest")):
        row = {k: paired(units, arm, ref, k) for k in OUTCOMES}
        print(f"  {name:18s} " + "   ".join(f"{k} {v['diff']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}]"
                                           for k, v in row.items()))
    print(f"  Holm over the two primary tests (gated - nearest): {rej}")
    f = followed(units)
    print("  the gated guard followed " + "; ".join(f"{k}: {v['harms']}/{v['units']} harmed" for k, v in f.items()))


if __name__ == "__main__":
    main()
