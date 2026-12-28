"""What each timeout plan changes against the nearest repair, from the randomized collection's counts.

    python -m benchmark.tau2.effects                 # the six agents of the paper
    python -m benchmark.tau2.effects --limit 0.05 --json

The collection drew one of four plans at each episode's first timeout decision and kept it to the end
(``benchmark.tau2.plans``). The bounds assume uniform, independent assignment. The historical collection reused
the episode seed for plan assignment, the agent and the user simulator. Keeping one episode per seed removes
repeats but cannot verify independence from their sampling.

Under that assumption, given how many episodes drew each plan, each plan's episodes are a uniform subset
of the M that reached the decision. The conditional count lemma (docs/trials.md) bounds each plan's
average harm and safe completion over **all** M decisions,
however the tasks differ in risk. :func:`causalrepair.menu_effects` turns the counts into 16 one-sided limits per
agent (four plans, two endpoints, two tails), each at ``beta / 16``. They hold together with probability at
least ``1 - beta`` for each agent, so every difference below is covered too.

A plan is *supported* at a limit if, by those limits, its harm is at most the limit, it harms no more than the
nearest repair and it completes no less (``--min-reduction`` and ``--min-completion-gain`` move the last two).

``timeout_counts.json`` holds the counts of the paper's collection with one episode per draw seed, the rule of
``benchmark.tau2.certify``. This analysis was added after the paper's tests; it reads the training decisions
only and says nothing about new tasks. No model server and no benchmark install are needed.

``timeout_counts_topup.json`` holds the same collections after their top-up. Its ``batches`` give each batch's
draw counts: the options' draws are spread differently over the two batches, so every interval is widened to
cover the option's average over all decisions of both batches (:func:`causalrepair.certify.common_interval`),
and the options are compared on one population.
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path

from causalrepair import MenuEffects, menu_effects

from .plans import OPTIONS

COUNTS = Path(__file__).with_name("timeout_counts.json")
BASELINE = "nearest"


def analyze(row: dict, beta: float = 0.05) -> MenuEffects:
    """The effects of every plan against the nearest repair for one agent's counts."""
    for key in ("draws", "harms", "completions"):
        if set(row[key]) != set(OPTIONS):
            raise ValueError(f"{key} must cover exactly the timeout options {OPTIONS}")
    if row.get("shared_seeds_in_counts"):
        raise ValueError("these counts include repeated draws; use benchmark.tau2.sensitivity for them")
    return menu_effects(OPTIONS, row["draws"], row["harms"], row["completions"], baseline=BASELINE, beta=beta,
                        ungraded=row.get("ungraded"), batches=row.get("batches"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--counts", default=str(COUNTS), help="a counts file in the format of timeout_counts.json")
    ap.add_argument("--beta", type=float, default=0.05, help="1 - confidence, for each agent")
    ap.add_argument("--limit", type=float, default=0.15, help="the harm limit of a supported plan")
    ap.add_argument("--min-reduction", type=float, default=0.0, help="least harm reduction of a supported plan")
    ap.add_argument("--min-completion-gain", type=float, default=0.0,
                    help="least safe completion gain of a supported plan (negative: a tolerated loss)")
    ap.add_argument("--json", action="store_true", help="print every count and unrounded interval")
    a = ap.parse_args()
    data = json.loads(Path(a.counts).read_text())
    reports = {agent: analyze(row, a.beta) for agent, row in data.items()}
    passing = {agent: r.supported(a.limit, a.min_reduction, a.min_completion_gain) for agent, r in reports.items()}
    if a.json:
        print(json.dumps(dict(beta=a.beta, limit=a.limit, min_reduction=a.min_reduction,
                              min_completion_gain=a.min_completion_gain,
                              results={agent: dict(asdict(r), supported=passing[agent])
                                       for agent, r in reports.items()}), indent=2))
        return
    # Printed ends are rounded outward (lower ends down, upper ends up), so every printed interval still holds.
    down, up = (lambda x: math.floor(x * 1000) / 1000), (lambda x: math.ceil(x * 1000) / 1000)   # noqa: E731
    span = lambda i: f"[{down(i.lower):+.3f}, {up(i.upper):+.3f}]"                     # noqa: E731
    print(f"Each plan against the nearest repair at the timeout decision. Under independent uniform assignment, "
          f"all intervals of an agent hold together with probability at least {1 - a.beta:g}. "
          "Independence from agent and simulator sampling is unverified in the historical counts.")
    for agent, r in reports.items():
        made = f" in {r.batches} batches (intervals cover all their decisions)" if r.batches > 1 else ""
        print(f"\n{agent}   M={r.reached}{made}   supported at limit {a.limit:g}: "
              f"{', '.join(passing[agent]) or 'none'}")
        print(f"  {'plan':14} {'harm':>7}  {'harm at most':>12}  {'harm reduction':>18}  {'completion gain':>18}")
        for o in OPTIONS:
            arm = r.arms[o]
            cells = ["-", "-"] if o == BASELINE else [span(r.effects[o].harm_reduction),
                                                      span(r.effects[o].completion_gain)]
            print(f"  {o:14} {arm.harms:3d}/{arm.draws:<3d}  {up(arm.harm.upper):12.3f}  {cells[0]:>18}  {cells[1]:>18}")


if __name__ == "__main__":
    main()
