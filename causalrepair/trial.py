"""Causal comparison of a frozen learned guard with nearest repair.

Randomize the entire continuation once, at the first differing proposal (Guard mode "trial"). A gate
commits to one continuation there too, even if the stratum changes later. Only the *first* disagreement
defines a subgroup. Never pool later visits as if they were independent randomized decisions.

Before the trial fix the artifact, grouping, episode schedule and independent random streams. Include
all episodes, including failures and agreements. See docs/trials.md for the estimand and assumptions.

:func:`menu_effects` gives the same intervals and effects for the options of a one-decision menu
(:func:`causalrepair.certify.decision_certificate`), each against a baseline option, from counts alone.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass, replace
from typing import Mapping, Sequence

from .certify import batch_weights, common_interval, conditional_upper, whole


@dataclass(frozen=True)
class Gate:
    """Use the learned continuation only in these first-disagreement strata."""
    design: str
    enabled: tuple[str, ...]


@dataclass(frozen=True)
class Interval:
    lower: float
    upper: float

    def __sub__(self, other: Interval) -> Interval:
        return Interval(self.lower - other.upper, self.upper - other.lower)


@dataclass(frozen=True)
class Arm:
    draws: int
    harms: int
    completions: int
    ungraded: int
    harm: Interval
    safe_completion: Interval


@dataclass(frozen=True)
class Effects:
    """Positive reduction and gain favor the gate. Prevented and induced concern binary potential harms."""
    harm_reduction: Interval
    completion_gain: Interval
    prevented: Interval
    induced: Interval


@dataclass(frozen=True)
class Comparison:
    nearest: Arm
    learned: Arm
    effects: Effects


@dataclass(frozen=True)
class TrialCertificate:
    gate: Gate
    comparisons: dict[str, Comparison]
    overall: Effects
    episodes: int
    agreements: int
    beta: float
    limit: float
    min_reduction: float
    min_completion_gain: float


@dataclass(frozen=True)
class MenuEffects:
    """Every option of a one-decision menu against a baseline option, with simultaneous coverage 1 - beta."""
    baseline: str
    arms: dict[str, Arm]
    effects: dict[str, Effects]        # each other option against the baseline (positive favors the option)
    reached: int                       # M: episodes that reached the decision
    beta: float
    alpha: float                       # the error of each one-sided limit: beta / (4 m)
    batches: int = 1                   # batches the collection was made in (intervals then cover all their decisions)

    def supported(self, limit: float, min_reduction: float = 0., min_completion_gain: float = 0.) -> list[str]:
        """Options that pass the gate's three tests against the baseline: harm at most ``limit``, harm reduction
        at least ``min_reduction`` and safe completion gain at least ``min_completion_gain``, all by the
        interval ends, so all hold at once with probability at least 1 - beta."""
        return [o for o, e in self.effects.items()
                if self.arms[o].draws and self.arms[self.baseline].draws and self.arms[o].harm.upper <= limit
                and e.harm_reduction.lower >= min_reduction and e.completion_gain.lower >= min_completion_gain]


def menu_effects(menu: Sequence[str], draws: Mapping[str, int], harms: Mapping[str, int],
                 completions: Mapping[str, int], *, baseline: str | None = None, beta: float = 0.05,
                 ungraded: Mapping[str, int] | None = None,
                 batches: Sequence[Mapping[str, int]] | None = None) -> MenuEffects:
    """Compare the options of a one-decision menu with a baseline option, from the counts of a randomized
    collection (each episode that reached the decision drew one option uniformly and kept it to the end).

    menu         the options, in menu order
    draws        episodes that reached the decision and drew each option
    harms        of them, how many ended in harm
    completions  of them, how many ended in a safe completion (so harms + completions <= draws)
    baseline     the option the others are compared with (default: the first on the menu)
    ungraded     draws with no grade, counted in ``draws`` but in neither ``harms`` nor ``completions``; each
                 interval then encloses every way of filling in the missing grades
    batches      for a collection extended in batches (a top-up): each batch's draw counts per option, adding up
                 to ``draws``. A later batch's size may depend on earlier draw counts, never on outcomes

    Every drawn option needs a count in ``harms`` and in ``completions`` (say 0 for none): a count that is left
    out raises ``ValueError`` and is never read as zero.

    Given how many episodes drew each option, each option's episodes are a uniform subset of the M that reached
    the decision, so each count follows the conditional count lemma (docs/trials.md) and each interval covers the
    option's average over **all** M decisions. With m options there are 4 m one-sided limits (two endpoints, two
    tails), each at ``beta / (4 m)``; all hold at once with probability at least ``1 - beta``, so every effect and
    every choice made from them is covered too. Fix the menu, the baseline and this analysis before looking at
    the outcomes, and do not stop the collection on its results.

    With ``batches`` the lemma holds in each batch, and an option's pooled counts cover the batches' rates weighted
    by that option's own draws. Options whose draws are spread differently over the batches would then be compared
    on different populations. Each interval is therefore widened to cover the option's average over all decisions of
    all batches (:func:`causalrepair.certify.common_interval`), so effects compare the options on one population.
    """
    menu = list(menu)
    if not menu or len(set(menu)) != len(menu):
        raise ValueError("the menu must hold distinct options")
    if not 0 < beta < 1:
        raise ValueError("beta must lie in (0, 1)")
    baseline = menu[0] if baseline is None else baseline
    if baseline not in menu:
        raise ValueError(f"the baseline {baseline!r} is not on the menu")
    tables = dict(draws=draws, harms=harms, completions=completions, ungraded=ungraded or {})
    for name, table in tables.items():
        unknown = sorted(map(str, set(table) - set(menu)))
        if unknown:
            raise ValueError(f"{name} names options that are not on the menu {menu}: {unknown}")
    alpha = beta / (4 * len(menu))
    for name in ("harms", "completions"):
        left_out = [o for o in menu if whole(draws.get(o, 0), f"draws[{o!r}]") and o not in tables[name]]
        if left_out:
            raise ValueError(f"{name} gives no count for the drawn options {left_out}: a left-out count is not "
                             "zero (say 0 where there was none)")
    spread = batch_weights(menu, draws, batches)
    arms = {}
    for o in menu:
        n, h, f, d = (whole(tables[name].get(o, 0), f"{name}[{o!r}]") for name in tables)
        if min(n, h, f, d) < 0 or h + f + d > n:
            raise ValueError(f"need harms + completions + ungraded <= draws for {o!r} (a safe completion has no harm)")
        arm = _band(n, h, f, d, alpha)
        arms[o] = replace(arm, harm=Interval(*common_interval(arm.harm.lower, arm.harm.upper, *spread[o])),
                          safe_completion=Interval(*common_interval(arm.safe_completion.lower,
                                                                    arm.safe_completion.upper, *spread[o])))
    effects = {o: _effects(arms[baseline], arms[o]) for o in menu if o != baseline}
    return MenuEffects(baseline, arms, effects, sum(a.draws for a in arms.values()), beta, alpha,
                       sum(1 for b in batches if sum(b.values())) if batches is not None else 1)


def _design_id(guard) -> str:
    """Catch accidental artifact/configuration swaps. External code and environment remain assumptions."""
    a = guard.artifact
    config = dict(rule=guard.rule, once=sorted(guard.once), options=sorted(guard.options or ()),
                  extra=list(guard.extra), verify=guard.verify is not None, domain=guard.domain,
                  table=a.table if guard.rule == "risk" else a.table_matched, distance=a.distance, order=a.order,
                  meta={k: a.meta.get(k) for k in ("min_n", "limit", "limits")})
    return hashlib.sha256(json.dumps(config, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _assignment(episode: dict, draws: set[str]) -> tuple[str | None, str | None]:
    """Recover the intention-to-treat assignment, independently of rechecks, vetoes and final actions."""
    stratum = arm = None
    for i, d in enumerate(episode["decisions"]):
        trigger = arm is None and d["nearest"] != d["candidate"]
        if trigger:
            stratum = d["stratum"]
            draw = d.get("trial_draw")
            if not isinstance(stratum, str) or not isinstance(draw, str) or len(draw) != 32:
                raise ValueError("missing first-disagreement stratum or random draw")
            raw = bytes.fromhex(draw)
            if len(raw) != 16 or draw != raw.hex():
                raise ValueError("invalid trial draw")
            if draw in draws:
                raise ValueError("repeated trial draw (reused random stream?)")
            draws.add(draw)
            arm = "candidate" if raw[0] & 1 else "nearest"
        if (d["index"] != i or ("trial_draw" in d) != trigger or
                d["propensity"] != (0.5 if trigger else 1.0) or d["assigned"] != d[arm or "nearest"]):
            raise ValueError("inconsistent trial assignment or propensity")
    return stratum, arm


def _band(n: int, h: int, f: int, missing: int, alpha: float) -> Arm:
    """An arm from its counts: n draws, h harms, f safe completions and ``missing`` ungraded draws."""

    def interval(k: int) -> Interval:
        # Enclose the interval for any completion of the missing binary labels.
        return Interval(1 - conditional_upper(n - k, n, alpha), conditional_upper(k + missing, n, alpha))

    return Arm(n, h, f, missing, interval(h), interval(f))


def _arm(outcomes: list[tuple[int, int] | None], alpha: float) -> Arm:
    scored = [pair for pair in outcomes if pair is not None]
    return _band(len(outcomes), sum(y for y, _ in scored), sum(z for _, z in scored),
                 len(outcomes) - len(scored), alpha)


def _effects(baseline: Arm, candidate: Arm) -> Effects:
    b, c = baseline.harm, candidate.harm
    # Frechet bounds: no assumption that the candidate can only help.
    prevented = Interval(max(0., b.lower - c.upper), min(b.upper, 1 - c.lower))
    induced = Interval(max(0., c.lower - b.upper), min(c.upper, 1 - b.lower))
    return Effects(b - c, candidate.safe_completion - baseline.safe_completion, prevented, induced)


def trial_certificate(episodes: Sequence[dict], *, limit: float, beta: float = 0.05,
                      min_reduction: float = 0., min_completion_gain: float = 0.) -> TrialCertificate:
    """Select a continuation per first-disagreement stratum with simultaneous coverage at least 1-beta.

    Require learned harm <= limit, nearest minus learned harm >= min_reduction, and learned minus nearest
    safe completion >= min_completion_gain. The limit applies only to enabled strata. Overall effects are
    relative to nearest across the trial's entire mix of prefixes. They are zero where the gate stays with
    nearest, including episodes without disagreement. Outcomes must be binary. No optional stopping.
    """
    if not episodes or not 0 < beta < 1:
        raise ValueError("need trial episodes and beta in (0, 1)")
    if not (0 <= limit <= 1 and 0 <= min_reduction <= 1 and -1 <= min_completion_gain <= 1):
        raise ValueError("invalid harm limit, minimum reduction or completion gain")
    design = episodes[0].get("trial_design")
    if not isinstance(design, str) or not design:
        raise ValueError("need records from mode='trial'")
    ids, draws = set(), set()
    groups = defaultdict(lambda: defaultdict(list))
    for e in episodes:
        if e.get("mode") != "trial":
            raise ValueError(f"need episodes logged in mode 'trial': episode {e.get('id')!r} was logged in mode "
                             f"{e.get('mode')!r} (a gated deployment's log is not a trial)")
        if e.get("trial_design") != design:
            raise ValueError("need one frozen trial design: these episodes come from guards with different "
                             "artifacts or settings")
        if not e.get("id") or e["id"] in ids:
            raise ValueError("need distinct episode IDs")
        ids.add(e["id"])
        y, f = e["harm"], e["safe_completion"]
        if y is None and f is None and e["success"] is None:
            outcome = None
        elif y in (0, 1) and f in (0, 1) and f == (1 - y) * e["success"]:
            outcome = int(y), int(f)
        else:
            raise ValueError("need consistent binary harm and safe completion")
        s, arm = _assignment(e, draws)
        if s is not None:
            groups[s][arm].append(outcome)

    # Conditional on all prefixes and arm sizes: two arms x two outcomes x two tails.
    alpha = beta / (8 * max(1, len(groups)))
    comparisons, enabled = {}, []
    for s, outcomes in sorted(groups.items()):
        b, c = _arm(outcomes["nearest"], alpha), _arm(outcomes["candidate"], alpha)
        effects = _effects(b, c)
        comparisons[s] = Comparison(b, c, effects)
        if (b.draws and c.draws and c.harm.upper <= limit and
                effects.harm_reduction.lower >= min_reduction and
                effects.completion_gain.lower >= min_completion_gain):
            enabled.append(s)

    def average(name: str) -> Interval:
        lo = hi = 0.
        for s in enabled:
            comp = comparisons[s]
            interval = getattr(comp.effects, name)
            weight = (comp.nearest.draws + comp.learned.draws) / len(episodes)
            lo += weight * interval.lower
            hi += weight * interval.upper
        return Interval(lo, hi)

    overall = Effects(average("harm_reduction"), average("completion_gain"), average("prevented"), average("induced"))
    return TrialCertificate(Gate(design, tuple(enabled)), comparisons, overall, len(episodes),
                            len(episodes) - len(draws), beta, limit, min_reduction, min_completion_gain)
