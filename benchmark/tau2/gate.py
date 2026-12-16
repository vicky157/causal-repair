"""Certify a fitted guard against the nearest repair from a first-disagreement trial, and freeze its gate.

    python -m benchmark.tau2.gate runs/tau2/collect_trial_timeouts/Qwen3.5-9B/trial \\
        --limit 0.15 --min-completion-gain -0.05 --out gates/tau2/Qwen3.5-9B.json

The trial (arm trial of ``benchmark.tau2.run``) computed both guards at every write. At the first write where they
differed, it assigned the episode to one of them with probability 1/2, and that guard acted until the episode ended.
Episodes are grouped by the stratum of that first difference. :func:`causalrepair.trial_certificate` gives every
group one-sided limits, valid together with probability at least ``1 - beta``, for harm and safe completion under
each guard. A group is switched on if the fitted guard's harm is at most the limit, is lower than the nearest
repair's by at least ``--min-reduction``, and its safe completion is not lower by more than
``--min-completion-gain`` allows, each shown by the limits. Arm gated then follows the fitted guard only where its
first difference falls in a group that is switched on.

Every episode of the trial counts, whatever became of it: one that never reached a difference, and one that could
not be graded, whose outcome each limit takes at its worse value. Three rules keep the assumptions true of the data:
    one agent     a gate covers one agent's trial; episodes of several agents raise ValueError, and arm gated
                  refuses a gate issued for another agent
    one design    every episode must come from the same fitted guard, settings and domain (the library compares a
                  hash of them), and arm gated refuses a gate whose design is not the one it runs
    no second fit the size of the trial is fixed before it starts; run all of it, fit once, and never overwrite a
                  gate (``--force`` is for a file written by mistake)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

from causalrepair import Gate, trial_certificate

from ..common.records import dump, load_episodes
from .plans import same_agent


def trial_episodes(roots: list[str], domain: str) -> list[dict]:
    """The episodes of one agent's trial in one domain, scored or not, with ids that tell trials apart."""
    eps = [e for e in load_episodes(roots, scored_only=False) if e.get("domain") == domain]
    if not eps:
        raise ValueError(f"no {domain} episodes under {roots}")
    agents = sorted({str(e.get("model")) for e in eps})
    if len(agents) > 1:
        raise ValueError(f"a gate covers one agent's trial; these episodes come from {agents}")
    out = []
    for e in eps:
        e = dict(e, id=f"{e['domain']}|{e.get('task_id', e.get('id'))}|{e.get('trial')}")
        if e.get("unscored"):                           # no outcome: every limit takes its worse value
            e.update(harm=None, success=None, safe_completion=None)
        out.append(e)
    return out


def fit(episodes: list[dict], limit: float, beta: float = 0.05, min_reduction: float = 0.0,
        min_completion_gain: float = 0.0) -> dict:
    """The gate file of one trial: the design, the groups switched on, and what each group showed."""
    cert = trial_certificate(episodes, limit=limit, beta=beta, min_reduction=min_reduction,
                             min_completion_gain=min_completion_gain)
    groups = len(cert.comparisons)
    return dict(design=cert.gate.design, enabled=list(cert.gate.enabled), domain=episodes[0]["domain"],
                model=episodes[0].get("model"), limit=limit, beta=beta, min_reduction=min_reduction,
                min_completion_gain=min_completion_gain, level=beta / (8 * max(1, groups)),
                episodes=cert.episodes, without_a_difference=cert.agreements,
                ungraded=sum(e["harm"] is None for e in episodes),
                groups={s: asdict(c) for s, c in cert.comparisons.items()}, overall=asdict(cert.overall),
                rule="a group is switched on if the fitted guard's harm is at most the limit, lower than the "
                     "nearest repair's by at least min_reduction, and its safe completion higher by at least "
                     "min_completion_gain (each by the one-sided limits at this level)")


def load_gate(path: str | Path, model: str | None = None, domain: str | None = None) -> Gate:
    """The frozen gate in a file written by this module. ``model`` and ``domain``: refuse a gate issued for
    another agent or domain."""
    g = json.loads(Path(path).read_text())
    if not isinstance(g, dict) or not isinstance(g.get("design"), str) or not isinstance(g.get("enabled"), list):
        raise ValueError(f"{path} is not a gate file (python -m benchmark.tau2.gate writes one)")
    if model is not None and g.get("model") and not same_agent(str(g["model"]), model):
        raise ValueError(f"the gate {path} was issued for {g['model']}, not for {model}")
    if domain is not None and g.get("domain") and g["domain"] != domain:
        raise ValueError(f"the gate {path} was fitted in domain {g['domain']}, not {domain}")
    return Gate(g["design"], tuple(g["enabled"]))


def show(g: dict) -> None:
    print(f"{g['model']} {g['domain']}: {g['episodes']} episodes, {g['without_a_difference']} without a difference, "
          f"{g['ungraded']} ungraded; limit {g['limit']}, level {g['level']:.5f}")
    for s, c in g["groups"].items():
        b, l, fx = c["nearest"], c["learned"], c["effects"]
        print(f"  {s}: nearest {b['harms']}/{b['draws']} harmed, fitted {l['harms']}/{l['draws']} "
              f"(at most {l['harm']['upper']:.3f}); harm reduction at least {fx['harm_reduction']['lower']:+.3f}, "
              f"completion gain at least {fx['completion_gain']['lower']:+.3f} -> "
              f"{'ON' if s in g['enabled'] else 'off'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="+", help="folders or files with the trial's episode records (arm trial)")
    ap.add_argument("--domain", default="telecom")
    ap.add_argument("--limit", type=float, required=True, help="harm limit a switched-on group must meet")
    ap.add_argument("--beta", type=float, default=0.05)
    ap.add_argument("--min-reduction", type=float, default=0.0)
    ap.add_argument("--min-completion-gain", type=float, default=0.0,
                    help="lowest change in safe completion accepted (for example -0.05)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--force", action="store_true", help="overwrite an existing gate (a gate is fitted once)")
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists() and not a.force:
        sys.exit(f"{out} exists: a gate is fitted once and then frozen (--force overwrites a file written by mistake)")
    try:
        g = fit(trial_episodes(a.runs, a.domain), a.limit, a.beta, a.min_reduction, a.min_completion_gain)
    except ValueError as exc:
        sys.exit(str(exc))
    g["frozen_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    dump(out, g)
    show(g)
    print(f"gate frozen in {out}: {g['enabled'] or 'no group switched on (arm gated is the nearest repair)'}")


if __name__ == "__main__":
    main()
