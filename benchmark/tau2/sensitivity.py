"""Reanalyse published τ² telecom timeout counts without the private episode logs.

Run ``python -m benchmark.tau2.sensitivity`` or add ``--json``. This is a retrospective
sensitivity analysis. It does not create a deployment certificate.

For each Qwen agent the paper gives totals by option and the repository gives the
number of repeated draws, but their options and outcomes are unknown. Enumerate
every allocation of those removals consistent with the counts. A range is the
minimum and maximum of a *confidence bound* over those allocations. Only the
worst endpoint survives all allocations. The GPT counts already exclude repeats.

The repository now also holds the counts with one episode per seed
(``timeout_counts.json``, with safe completions). ``benchmark.tau2.effects``
analyses those exactly, and ``--counts benchmark/tau2/timeout_counts.json``
runs this analysis on them; the label-error analysis below then needs no ranges.

Assume independent, uniformly randomized plans after keeping the first episode
per seed. The original guard reused episode seeds. Removing repeats cannot
verify independence from pre-decision histories or potential outcomes. We use
historical harm labels as published. The three failed episodes after a draw
mentioned in benchmark/README.md cannot be regraded from these aggregates.

Each risk column is a separate simultaneous family per agent.
For the reduction in average harm from replacing nearest,
use a separate family of four tails: one lower bound for nearest and three
upper bounds for the alternatives. All target the same reached histories.
Add ``--across-agents`` to split each family's 5% error budget across agents.
With ``--label-errors K`` allow up to K arbitrary wrong harm labels per agent
after deduplication. Each reported bound takes the worst case for its own claim.
"""
from __future__ import annotations

import argparse
import json
from functools import cache
from pathlib import Path

from causalrepair.certify import clopper_pearson, conditional_upper, hoeffding_condition, whole

from .plans import OPTIONS

COUNTS = Path(__file__).with_name("published_counts.json")
BETA = 0.05
LIMIT = 0.05
METHODS = ("design_valid", "one_sided", "conditional")


def _allocations(counts, remaining):
    """Yield tuples of (draws, harms) after removing exactly 'remaining' repeated draws."""
    if not counts:
        if remaining == 0:
            yield ()
        return
    n, x = counts[0]
    # At least one episode must survive in each observed arm (the first for its seed).
    for removed in range(min(remaining, max(0, n - 1)) + 1):
        for rest in _allocations(counts[1:], remaining - removed):
            for lost_harms in range(max(0, removed - (n - x)), min(removed, x) + 1):
                yield ((n - removed, x - lost_harms), *rest)


def analyze(row: dict, beta: float = BETA, label_errors: int = 0) -> dict:
    """Compute ranges at the given per-agent error level for each family."""
    if any(set(row[key]) != set(OPTIONS) for key in ("draws", "harms")):
        raise ValueError("counts must cover exactly the timeout options")
    counts = [(whole(row["draws"][o], "draws"), whole(row["harms"][o], "harms")) for o in OPTIONS]
    label_errors = whole(label_errors, "label errors")
    if label_errors < 0:
        raise ValueError("label errors must be nonnegative")
    repeats = whole(row["shared_seeds_in_counts"], "repeated draws")
    if any(not 0 <= x <= n for n, x in counts) or not 0 <= repeats <= sum(max(0, n - 1) for n, _ in counts):
        raise ValueError("invalid harms, draws or repeated draws")
    reached = sum(n for n, _ in counts) - repeats
    m = len(OPTIONS)
    alpha = beta / m
    ok, _ = hoeffding_condition(reached, m, beta)

    @cache
    def bounds(n, x):
        legacy = min(1., m * clopper_pearson(x, reached, alpha)[1]) if ok else 1.
        one_sided = min(1., m * conditional_upper(x, reached, alpha))
        return legacy, one_sided, conditional_upper(x, n, alpha)

    @cache
    def lower(n, x):
        return 1. - conditional_upper(n - x, n, alpha)

    ranges = {o: {} for o in OPTIONS}
    count = 0
    for retained in _allocations(counts, repeats):
        count += 1
        nb, xb = retained[OPTIONS.index("nearest")]
        for o, (n, x) in zip(OPTIONS, retained):
            values = dict(zip(METHODS, bounds(n, min(n, x + label_errors))))
            if o != "nearest":
                # Use the same allocation for both options to avoid removing a repeat twice.
                # Split the label budget: reduce baseline harms by k and increase candidate harms
                # with the rest. Monotonicity makes the other directions unnecessary.
                values["reduction_lower"] = min(
                    lower(nb, xb - k) - bounds(n, min(n, x + label_errors - k))[2]
                    for k in range(min(xb, label_errors) + 1))
            for key, value in values.items():
                lo, hi = ranges[o].get(key, (value, value))
                ranges[o][key] = (min(lo, value), max(hi, value))
    for result in ranges.values():
        result["passes"] = {k: "all" if result[k][1] <= LIMIT else "some" if result[k][0] <= LIMIT else "none"
                            for k in METHODS}
    return dict(reached=reached, allocations=count, options=ranges)


def _span(pair):
    lo, hi = pair
    return f"{lo:.4f}" if lo == hi else f"{lo:.4f}..{hi:.4f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--json", action="store_true", help="include sources and unrounded bounds")
    parser.add_argument("--across-agents", action="store_true", help="control each family's error across all agents")
    parser.add_argument("--label-errors", type=int, default=0, help="max wrong harm labels per agent")
    parser.add_argument("--counts", default=str(COUNTS),
                        help="another counts file, such as benchmark/tau2/timeout_counts.json (one episode per seed)")
    args = parser.parse_args()
    if args.label_errors < 0:
        parser.error("--label-errors must be nonnegative")
    data = json.loads(Path(args.counts).read_text())
    beta = BETA / len(data) if args.across_agents else BETA
    results = {agent: analyze(row, beta, args.label_errors) for agent, row in data.items()}
    if args.json:
        print(json.dumps(dict(beta_per_agent=beta, limit=LIMIT, label_errors=args.label_errors,
                              counts=data, results=results), indent=2))
        return
    scope = "across all agents" if args.across_agents else "per agent"
    print(f"Retrospective sensitivity to repeated draws. Each column is a separate 95% family {scope}.")
    print(f"Assumes independent randomization after deduplication. Allow up to {args.label_errors} "
          "wrong harm labels per agent.")
    print("Risk upper bounds and allocations passing 0.05 (all/some/none). Last column gives the")
    print("lower bound on harm reduction vs nearest. Ranges reflect unknown removals only.")
    for agent, report in results.items():
        print(f"\n{agent}   M={report['reached']}   possible count tables={report['allocations']}")
        print(f"{'plan':14} {'design_valid':21} {'one_sided':21} {'conditional':21} reduction_lower")
        for o, row in report["options"].items():
            cells = [f"{_span(row[k]):14} {row['passes'][k]:5}" for k in METHODS]
            reduction = _span(row["reduction_lower"]) if o != "nearest" else "-"
            print(f"{o:14} " + "  ".join([*cells, reduction]))


if __name__ == "__main__":
    main()
