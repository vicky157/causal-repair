"""Certified mode: selection-valid risk bounds for repair plans in a finite, resettable environment.

    model = FiniteModel(states, actions, horizon, successors, harm)
    evidence = Evidence.collect(model, sample, n=1000, rng=rng)        # randomized draws at every input
    plans = [Plan("retry", "retry"), Plan("check then retry", "check", then=rule), ...]
    cert = certify(evidence, plans, t=0, state="timed_out", limit=0.05)
    cert.selected, cert.statuses, cert.bounds["check then retry"]

A plan (a *repair contract*) is a first action plus a rule for later steps. Its risk is the probability of harm
by the horizon if we force the first action now and follow the rule afterwards. With probability at least
``1 - beta`` over the data, the bounds hold for every plan at once (Theorem 2), so they stay valid after the
guard picks one. Each plan gets a verdict: certified (upper bound within the limit), exceeds (lower bound above
it) or unresolved. ``certify`` returns the closest certified plan and says whether the data prove it the closest
plan within the limit (true minimality). ``BudgetPlanner`` keeps a risk budget while an agent replans (Theorem 3).

Assumptions (checked by you, not by this code): fix the inputs and sample sizes independently of the observed
transitions (the intervals do not cover optional stopping). Draws at each input are independent and come from
forcing that action (randomized after the proposal is seen); the state holds everything that matters for what
happens next; the environment at deployment is the one sampled; every call passes the executor.

One decision in an open-ended benchmark (no resettable simulator, so no finite model):

    cert = decision_certificate(["retry", "confirm", "verify", "check"], draws={...}, harms={...}, limit=0.15,
                                distance={"retry": 0, "confirm": 2, "verify": 2, "check": 2}, completion={...})
    cert.selected, cert.certified, cert.options["check"].design_valid

The guard meets one decision again and again (for example, the first repeat of a write whose call timed out). Each of
the M episodes that reach it draws one of the m options uniformly and applies it whenever the decision recurs in
that episode; ``draws[o]`` episodes drew option o and ``harms[o]`` of them ended in harm. The design-valid bound on
the harm rate of option o, averaged over the decisions reached, is ``m * U(X_o; M)``: U is the upper end of the
two-sided Clopper-Pearson interval at level ``beta / m`` for ``harms[o]`` harms out of M. Given everything before the
decisions, X_o is a sum of M independent Bernoulli variables, so by Hoeffding's (1956) comparison with the binomial
the bounds of all options hold at once with probability at least ``1 - beta / 2`` whenever the tail condition
checked by :func:`hoeffding_condition` holds for this M (otherwise no option is certified). The bound fixed in
advance, the Clopper-Pearson interval at ``beta / m`` on ``harms[o]`` out of ``draws[o]``, is reported next to it.
Given the draw counts, the episodes that drew an option are a uniform subset of the M, and their harm count is
again distributed as a sum of independent Bernoulli variables, now with mean ``draws[o]`` times the same average
(the conditional count lemma, docs/trials.md). The two-sided Clopper-Pearson interval covers the mean of such a
sum (Mattner and Tasto, 2015, Theorem 1.3; Theorem 1.12 in the arXiv version), so this bound holds for the logged
decisions too, however the tasks differ. The guard takes the closest option whose bound is within
the limit (ties by estimated completion, then menu order); with none, it falls back to the closest option on the
menu and records the decision as uncertified (no guarantee).

Alternatively, preselect bound="conditional" for one-sided simultaneous coverage 1 - beta. Conditional on
assignment counts, each option receives a simple random subset of the reached episodes. The resulting count
has a Poisson-binomial law even with different risks per episode. See docs/trials.md for proof and assumptions.
Do not pick the most favorable method after seeing outcomes.
"""
from __future__ import annotations

import math
import numbers
import warnings
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Hashable, Iterable, Mapping, Sequence

import numpy as np

Action = Hashable
State = Hashable
Rule = Callable[[int, State], "Action | Mapping[Action, float]"]


class FiniteModel:
    """The finite environment: states, actions, horizon, the possible next states of each input, and harm.

    successors: ``successors(t, state, action) -> iterable of next states`` (known from trusted tool semantics;
                observing a next state outside this set is an error).
    harm:       ``harm(state) -> float in [0, 1]`` at the horizon (1 if the harmful event happened).
    """

    def __init__(self, states: Sequence[State], actions: Sequence[Action], horizon: int,
                 successors: Callable[[int, State, Action], Iterable[State]], harm: Callable[[State], float]) -> None:
        self.states, self.actions, self.T = list(states), list(actions), whole(horizon, "horizon")
        if self.T < 1 or not self.states or not self.actions:
            raise ValueError("need a positive horizon and nonempty states and actions")
        self.si = {s: i for i, s in enumerate(self.states)}
        self.ai = {a: i for i, a in enumerate(self.actions)}
        if len(self.si) != len(self.states) or len(self.ai) != len(self.actions):
            raise ValueError("states and actions must be unique")
        S, A = len(self.states), len(self.actions)
        self.succ = np.zeros((self.T, S, A, S), dtype=bool)
        for t in range(self.T):
            for s in self.states:
                for a in self.actions:
                    for s2 in successors(t, s, a):
                        self.succ[t, self.si[s], self.ai[a], self.si[s2]] = True
        self.y = np.array([float(harm(s)) for s in self.states])
        if not np.all(np.isfinite(self.y)) or np.any(self.y < 0) or np.any(self.y > 1):
            raise ValueError("harm must lie in [0, 1]")

    def _time(self, t: int, *, terminal: bool = False) -> int:
        """Reject negative indexing, which would use another step's evidence or policy."""
        t = whole(t, "time step")
        last = self.T if terminal else self.T - 1
        if not 0 <= t <= last:
            raise ValueError(f"time step must lie in [0, {last}]")
        return t

    def suffix(self, rule: Rule | None) -> np.ndarray:
        """A plan's rule as a stochastic table pi[t, s, a] (uniform where the rule is None)."""
        T, S, A = self.T, len(self.states), len(self.actions)
        pi = np.full((T, S, A), 1.0 / A)
        if rule is None:
            return pi
        for t in range(T):
            for s in self.states:
                out = rule(t, s)
                row = np.zeros(A)
                if isinstance(out, Mapping):
                    for a, p in out.items():
                        row[self.ai[a]] = p
                else:
                    row[self.ai[out]] = 1.0
                total = row.sum()
                if not math.isclose(total, 1.0, rel_tol=1e-12) or np.any(row < 0):
                    raise ValueError(f"rule at (t={t}, state={s!r}) is not a probability over actions")
                pi[t, self.si[s]] = row / total
        return pi


# --------------------------------------------------------------------------------------------- evidence

def _box(counts: np.ndarray, beta: float, succ: np.ndarray, rows: np.ndarray, method: str):
    """Coordinate intervals valid at level beta / M_K (M_K = sum of successor-set sizes over the inputs);
    by a union bound all hold together with probability >= 1 - beta. Inputs without data get the simplex."""
    x = np.asarray(counts, dtype=float)
    n = x.sum(-1)
    ph = np.divide(x, n[..., None], out=np.zeros_like(x), where=n[..., None] > 0)
    if np.any((x > 0) & ~succ):
        raise ValueError("observed a next state outside its declared successor set")
    M = max(int(succ[rows].sum()), 1)
    if method == "hoeffding":
        eps = np.sqrt(math.log(2 * M / beta) / (2 * np.maximum(n, 1)))[..., None]
        lo, hi = ph - eps, ph + eps
    elif method == "clopper_pearson":
        from scipy.stats import beta as beta_dist
        a = beta / M
        nn = np.broadcast_to(n[..., None], x.shape)
        with np.errstate(all="ignore"):
            lo = np.where(x > 0, beta_dist.ppf(a / 2, x, nn - x + 1), 0.0)
            hi = np.where(x < nn, beta_dist.ppf(1 - a / 2, x + 1, nn - x), 1.0)
        lo, hi = np.nan_to_num(lo, nan=0.0), np.nan_to_num(hi, nan=1.0)
    else:
        raise ValueError('method must be "clopper_pearson" or "hoeffding"')
    lo = np.where(succ, np.clip(lo, 0.0, 1.0), 0.0)
    hi = np.where(succ, np.clip(hi, 0.0, 1.0), 0.0)
    free = (n == 0) | ~rows
    lo[free] = 0.0
    hi[free] = np.where(succ[free], 1.0, 0.0)
    return lo, hi, np.where(rows, n, 0)


def _counts(counts, shape: tuple) -> np.ndarray:
    """Transition counts as int64, checked: the model's shape (horizon, states, actions, next states) and whole,
    nonnegative numbers. A fraction (a rate passed for a count) raises ``ValueError`` rather than being truncated
    to other evidence."""
    x = np.asarray(counts)
    if x.shape != tuple(shape):
        raise ValueError(f"counts must have shape {tuple(shape)} (horizon, states, actions, next states), not {x.shape}")
    if x.dtype.kind not in "iu":
        if x.dtype.kind != "f" or not np.all(np.isfinite(x)) or np.any(x != np.floor(x)):
            raise ValueError("counts must be whole numbers (observed transitions), not rates or probabilities")
    if np.any(x < 0):
        raise ValueError("counts cannot be negative")
    # _box uses float64 for n and n - x + 1. Keep those integers exact and avoid int64 wraparound.
    if np.any(x.sum(-1, dtype=float) >= 2**53):
        raise ValueError("each row must contain fewer than 2**53 observations")
    return x.astype(np.int64)


class Evidence:
    """Simultaneous interval bounds on every transition probability, from randomized draws. ``counts[t, s, a, s2]``
    is how often the next state s2 followed action a in state s at step t (whole numbers). Optional ``inputs``
    is a fixed mask of shape (horizon, states, actions) indicating which inputs to use."""

    def __init__(self, model: FiniteModel, counts: np.ndarray, beta: float = 0.05, method: str = "clopper_pearson",
                 inputs: np.ndarray | None = None) -> None:
        if not 0 < beta < 1:
            raise ValueError("beta must lie in (0, 1)")
        self.model, self.beta, self.method = model, beta, method
        self.counts = _counts(counts, model.succ.shape)
        rows = self.counts.sum(-1) > 0 if inputs is None else np.asarray(inputs)
        if rows.shape != self.counts.shape[:-1] or not np.all((rows == 0) | (rows == 1)):
            raise ValueError(f"inputs must be a boolean mask of shape {self.counts.shape[:-1]}")
        rows = rows.astype(bool, copy=False)
        self.lower, self.upper, self.n = _box(self.counts, beta, model.succ, rows, method)

    @classmethod
    def from_draws(cls, model: FiniteModel, draws: Mapping[tuple[int, State, Action], Sequence[State]],
                   beta: float = 0.05, method: str = "clopper_pearson") -> Evidence:
        """``draws[(t, state, action)]`` lists observed next states (independent draws after forcing the action)."""
        S, A = len(model.states), len(model.actions)
        counts = np.zeros((model.T, S, A, S), dtype=np.int64)
        for (t, s, a), nxt in draws.items():
            row = counts[model._time(t), model.si[s], model.ai[a]]
            for s2 in nxt:
                row[model.si[s2]] += 1
        return cls(model, counts, beta, method)

    @classmethod
    def collect(cls, model: FiniteModel, sample: Callable[[int, State, Action, np.random.Generator], State], n: int,
                rng: np.random.Generator, inputs: Iterable[tuple[int, State, Action]] | None = None,
                beta: float = 0.05, method: str = "clopper_pearson") -> Evidence:
        """Draw ``n`` next states at each input (all inputs by default) from a resettable simulator."""
        n = whole(n, "sample size")
        if n < 0:
            raise ValueError("sample size cannot be negative")
        todo = ([(model._time(t), s, a) for t, s, a in inputs] if inputs is not None else
                [(t, s, a) for t in range(model.T) for s in model.states for a in model.actions])
        return cls.from_draws(model, {k: [sample(*k, rng) for _ in range(n)] for k in todo}, beta, method)

    def interval(self, t: int, state: State, action: Action) -> dict[State, tuple[float, float]]:
        m, i, j = self.model, self.model.si[state], self.model.ai[action]
        t = m._time(t)
        return {s2: (float(self.lower[t, i, j, k]), float(self.upper[t, i, j, k]))
                for k, s2 in enumerate(m.states) if m.succ[t, i, j, k]}


# --------------------------------------------------------------------------------------------- robust evaluation

def _extremal(values: np.ndarray, lower: np.ndarray, upper: np.ndarray, maximize: bool) -> np.ndarray:
    """max (or min) of p @ values over the box [lower, upper] intersected with the simplex, row-wise; solved
    exactly by giving the free mass to the successors in order of value."""
    order = np.argsort(-values if maximize else values, kind="stable")
    p = lower.copy()
    remaining = np.maximum(0.0, 1.0 - p.sum(-1))
    for j in order:
        add = np.maximum(np.minimum(remaining, upper[..., j] - p[..., j]), 0.0)
        p[..., j] += add
        remaining = remaining - add
    if np.all(np.isfinite(values)):
        return p @ values
    # an infinite value (a next state with no admissible action) counts only where it gets probability
    with np.errstate(invalid="ignore"):
        return np.where(p > 0, p * values, 0.0).sum(-1)


def robust_q(ev: Evidence, pi: np.ndarray):
    """Lower and upper Q[t, s, a] (risk of forcing a at (t, s), then following pi) and support flags."""
    lo_k, hi_k, n, y = ev.lower, ev.upper, ev.n, ev.model.y
    T, S, A, _ = lo_k.shape
    Vlo, Vhi, Vsup = y.copy(), y.copy(), np.ones(S, dtype=bool)
    Qlo, Qhi, Qsup = np.zeros((T, S, A)), np.zeros((T, S, A)), np.zeros((T, S, A), dtype=bool)
    for t in range(T - 1, -1, -1):
        Qlo[t] = _extremal(Vlo, lo_k[t], hi_k[t], maximize=False)
        Qhi[t] = _extremal(Vhi, lo_k[t], hi_k[t], maximize=True)
        Qsup[t] = (n[t] > 0) & np.all(Vsup[None, None, :] | ~(hi_k[t] > 0), axis=-1)
        Vlo = (pi[t] * Qlo[t]).sum(-1)
        Vhi = (pi[t] * Qhi[t]).sum(-1)
        Vsup = np.all(Qsup[t] | (pi[t] == 0), axis=-1)
    return np.clip(Qlo, 0, 1), np.clip(Qhi, 0, 1), Qsup


# --------------------------------------------------------------------------------------------- plans and selection

@dataclass(frozen=True)
class Plan:
    """A repair plan: a first action, a rule for later steps (None: the plan ends after the first action, and
    later steps are uniform, which makes the bound conservative only if harm cannot depend on them), a distance
    from the agent's proposal, and whether the policy allows it on every branch."""
    name: str
    first: Action
    then: Rule | None = None
    distance: float = 0.0
    eligible: bool = True


class Verdict(str, Enum):
    CERTIFIED = "certified"
    EXCEEDS = "exceeds_limit"
    UNRESOLVED = "unresolved"
    POLICY_REJECTED = "policy_rejected"


@dataclass(frozen=True)
class Bounds:
    lower: float
    upper: float
    supported: bool

    def verdict(self, limit: float) -> Verdict:
        if not self.supported:
            return Verdict.UNRESOLVED
        if self.upper <= limit:
            return Verdict.CERTIFIED
        if self.lower > limit:
            return Verdict.EXCEEDS
        return Verdict.UNRESOLVED


@dataclass
class Certificate:
    selected: str | None
    statuses: dict[str, Verdict]
    bounds: dict[str, Bounds]
    true_minimum: bool          # every closer eligible plan is proven above the limit
    limit: float
    beta: float
    reason: str
    order: list[str] = field(default_factory=list)


def plan_bounds(ev: Evidence, plan: Plan, t: int, state: State) -> Bounds:
    t = ev.model._time(t)
    pi = ev.model.suffix(plan.then)
    qlo, qhi, qs = robust_q(ev, pi)
    i, j = ev.model.si[state], ev.model.ai[plan.first]
    return Bounds(float(qlo[t, i, j]), float(qhi[t, i, j]), bool(qs[t, i, j]))


def policy_ok(model: FiniteModel, plan: Plan, t: int, state: State,
              allowed: Callable[[int, State, Action], bool]) -> bool:
    """True if every action the plan can take, on every branch the environment allows, passes ``allowed``."""
    t = model._time(t)
    pi = model.suffix(plan.then)
    frontier = {(t, model.si[state])}
    first = True
    while frontier:
        nxt = set()
        for tt, i in frontier:
            if tt >= model.T:
                continue
            acts = [model.ai[plan.first]] if first else [j for j in range(len(model.actions)) if pi[tt, i, j] > 0]
            for j in acts:
                if not allowed(tt, model.states[i], model.actions[j]):
                    return False
                for k in np.flatnonzero(model.succ[tt, i, j]):
                    nxt.add((tt + 1, int(k)))
        first, frontier = False, nxt
    return True


def certify(ev: Evidence, plans: Sequence[Plan], t: int, state: State, limit: float) -> Certificate:
    """The closest certified plan (Algorithm 1), with every plan's verdict and whether true minimality holds."""
    if not 0 <= limit <= 1:
        raise ValueError("the limit must be a probability")
    names = [p.name for p in plans]
    if len(set(names)) != len(names):
        raise ValueError("plan names must be unique")
    order = sorted(plans, key=lambda p: (p.distance, p.name))
    bounds = {p.name: plan_bounds(ev, p, t, state) for p in order}
    statuses = {p.name: (bounds[p.name].verdict(limit) if p.eligible else Verdict.POLICY_REJECTED) for p in order}
    chosen = next((p for p in order if statuses[p.name] is Verdict.CERTIFIED), None)
    if chosen is None:
        return Certificate(None, statuses, bounds, False, limit, ev.beta,
                           "no plan is certified; this is not a claim that doing nothing is safe",
                           [p.name for p in order])
    closer = [p for p in order if p.distance < chosen.distance]
    true_min = all(statuses[p.name] in (Verdict.POLICY_REJECTED, Verdict.EXCEEDS) for p in closer)
    return Certificate(chosen.name, statuses, bounds, true_min, limit, ev.beta,
                       "closest certified plan in the declared family", [p.name for p in order])


# --------------------------------------------------------------------------------------------- one decision

BOUNDS = ("design_valid", "fixed_in_advance", "conditional")


def whole(value, what: str) -> int:
    """A count as an int: an int, or a float or numpy number with no fractional part. Anything else (a rate such as
    0.9, a string, a bool, NaN) raises ``ValueError`` rather than being truncated to other evidence."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real) or not float(value).is_integer():
        raise ValueError(f"{what} must be a whole number (a count of decisions, not a rate), not {value!r}")
    return int(value)


def clopper_pearson(k: int, n: int, level: float) -> tuple[float, float]:
    """The two-sided Clopper-Pearson interval at error level ``level`` for ``k`` events in ``n`` trials ((0, 1)
    when ``n`` is 0)."""
    k, n = whole(k, "the number of events"), whole(n, "the number of trials")
    if not (0 <= k <= n):
        raise ValueError("need 0 <= k <= n")
    if not 0 < level < 1:
        raise ValueError("the level must lie in (0, 1)")
    if n == 0:
        return 0.0, 1.0
    from scipy.stats import beta as beta_dist
    lo = 0.0 if k == 0 else float(beta_dist.ppf(level / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1 - level / 2, k + 1, n - k))
    return lo, hi


def conditional_upper(k: int, n: int, alpha: float) -> float:
    """Upper confidence bound on mean risk across *all* reached episodes, conditional on n assigned.

    The arm must be a uniform size-n subset, with independent binary responses given the assignment and
    pre-decision histories. Use a per-tail error budget alpha. Mattner & Tasto (2014), Theorem 1.2 applied
    to the number of non-events, with confidence raised to at least 75% for their simplified formula.
    """
    k, n = whole(k, "events"), whole(n, "draws")
    if not 0 <= k <= n:
        raise ValueError("need 0 <= events <= draws")
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie in (0, 1)")
    if k == n:  # includes no data
        return 1.0
    alpha = min(alpha, 0.25)
    if k == n - 1:  # ordinary one-sided Clopper-Pearson can undercover here
        return 1.0 - alpha / n
    if k == 0:
        return -math.expm1(math.log(alpha) / n)
    from scipy.stats import beta as beta_dist
    upper = float(beta_dist.isf(alpha, k + 1, n - k))
    if not 0 <= upper <= 1:
        raise ArithmeticError("could not invert the binomial tail")
    return upper


def hoeffding_condition(reached: int, options: int, beta: float) -> tuple[bool, float]:
    """Whether the design-valid bound of :func:`decision_certificate` holds for ``reached`` decisions and
    ``options`` options at confidence ``1 - beta``, and the smallest tail probability checked.

    Each option's harm count is a sum of M independent Bernoulli variables with mean at most 1/m. Hoeffding (1956):
    P(X <= c) is at most the binomial's when c <= M * mean - 1, so the Clopper-Pearson upper bound keeps its level
    wherever its rejection region lies there. That holds if Binomial(M, (k+1)/M)(X <= k) > beta / (2m) for every k
    with (k+1)/M <= 1/m.

    With fewer decisions than options (M < m) no count lies in that range, and m * U(X; M) is at least 1 anyway, so
    nothing could be certified: the condition is reported as failing."""
    reached, options = whole(reached, "the number of decisions"), whole(options, "the number of options")
    if options < 1:
        raise ValueError("need at least one option")
    if reached < options:
        return False, 0.0
    from scipy.stats import binom
    worst = min(float(binom.cdf(k, reached, (k + 1) / reached)) for k in range(reached // options))
    return worst > beta / options / 2, worst


def _menu_options(menu: Sequence[str]) -> list[str]:
    options = list(menu)
    if not options or len(set(options)) != len(options):
        raise ValueError("the menu must hold distinct options")
    return options


def _check_options(menu: list[str], name: str, counts: Mapping[str, int]) -> None:
    unknown = sorted(map(str, set(counts) - set(menu)))
    if unknown:
        raise ValueError(f"{name} names options that are not on the menu {menu}: {unknown}")


def _draw_counts(menu: list[str], draws: Mapping[str, int], ungraded: Mapping[str, int],
                 *, zero_hint: str, **outcomes: Mapping[str, int]) -> dict[str, int]:
    """Require an explicit count for each outcome of every drawn option. Ungraded counts are optional."""
    _check_options(menu, "draws", draws)
    for name, table in outcomes.items():
        _check_options(menu, name, table)
    _check_options(menu, "ungraded", ungraded)

    counts = {o: whole(draws.get(o, 0), f"draws[{o!r}]") for o in menu}
    for name, table in outcomes.items():
        missing = [o for o in menu if counts[o] and o not in table]
        if missing:
            raise ValueError(f"{name} gives no count for the drawn options {missing}: a left-out count is not "
                             f"zero ({zero_hint})")
    return counts


def _batch_count(batches: Sequence[Mapping[str, int]] | None) -> int:
    """An unbatched collection counts as one batch. Ignore empty batches in an explicit schedule."""
    return 1 if batches is None else sum(1 for batch in batches if sum(batch.values()))


def batch_weights(menu: Sequence[str], draws: Mapping[str, int],
                  batches: Sequence[Mapping[str, int]] | None) -> dict[str, tuple[float, float, float]]:
    """How far each option's draws lie from the common population of a collection made in batches.

    ``batches`` gives each batch's draw counts per option (a later batch's size may depend on earlier draw counts,
    never on outcomes). Batch b holds the share v_b = M_b / M of all reached decisions and the share
    w_b = n_ob / N_o of option o's draws. An interval from the option's pooled counts covers the w-weighted average
    of the batches' rates, which differs between options when their shares differ. Per option this returns
    ``(low, high, unseen)``: the smallest and largest v_b / w_b over the batches that drew the option, and the
    share of decisions in batches that never drew it. :func:`common_interval` uses them to move an interval to the
    average over all M decisions. With fewer than two batches every option gets ``(1, 1, 0)``.
    """
    menu = list(menu)
    weights = {o: (1.0, 1.0, 0.0) for o in menu}
    if batches is None:
        return weights
    rows = []
    for i, batch in enumerate(batches):
        _check_options(menu, f"batch {i}", batch)
        row = {o: whole(batch.get(o, 0), f"batches[{i}][{o!r}]") for o in menu}
        if min(row.values()) < 0:
            raise ValueError("batch draw counts cannot be negative")
        size = sum(row.values())
        if size:
            rows.append((row, size))
    total = {o: sum(row[o] for row, _ in rows) for o in menu}
    mine = {o: whole(draws.get(o, 0), f"draws[{o!r}]") for o in menu}
    if total != mine:
        raise ValueError(f"the batches' draw counts {total} do not add up to draws {mine}")
    if len(rows) < 2:
        return weights
    reached = sum(total.values())
    for o, count in total.items():
        if not count:
            continue
        ratios = [(size / reached) / (row[o] / count) for row, size in rows if row[o]]
        unseen = sum(size for row, size in rows if not row[o]) / reached
        weights[o] = (min(ratios), max(ratios), unseen)
    return weights


def common_interval(lower: float, upper: float, low: float = 1.0, high: float = 1.0,
                    unseen: float = 0.0) -> tuple[float, float]:
    """Move an interval for an option's draw-weighted average to its average over all decisions of all batches.

    Let the interval cover mu = sum_b w_b p_b and let theta = sum_b v_b p_b, with ``low <= v_b / w_b <= high`` on
    the batches that drew the option and ``unseen`` the v-share of the others. Then
    ``low * mu <= theta <= high * mu + unseen``, and the same for the complements 1 - p_b, so on the interval's
    coverage event theta lies in the returned interval. Nothing is assumed about how the batches differ.
    """
    lo = max(0.0, low * lower, 1.0 - high * (1.0 - lower) - unseen)
    hi = min(1.0, high * upper + unseen, 1.0 - low * (1.0 - upper))
    return lo, hi


@dataclass(frozen=True)
class OptionBound:
    """The evidence and bounds for one option of a decision certificate."""
    name: str
    distance: float
    draws: int                     # episodes whose decision drew this option (N_o)
    harms: int                     # of them, how many were graded as harmed (X_o)
    completion: float | None       # estimated completion among them (breaks ties between certified options)
    design_valid: float            # m * U(X_o; M), at most 1 (1 when the Hoeffding condition fails)
    fixed_lower: float             # Clopper-Pearson interval at beta / m on X_o out of N_o (the bound fixed in advance)
    fixed_upper: float
    design_status: Verdict         # certified (design_valid <= limit) or unresolved
    fixed_status: Verdict          # certified, exceeds (fixed_lower > limit) or unresolved
    conditional: float = 1.0       # one-sided upper bound given the option counts
    conditional_status: Verdict = Verdict.UNRESOLVED
    ungraded: int = 0              # draws with no grade: harmed for every upper bound, unharmed for the lower one
    weights: tuple[float, float] = (1.0, 1.0)   # batches: smallest and largest (share of decisions / share of draws)

    @property
    def harm(self) -> float | None:
        """The harm rate among the episodes that drew this option, with an ungraded draw counted as harmed."""
        return (self.harms + self.ungraded) / self.draws if self.draws else None


@dataclass
class DecisionCertificate:
    """The certificate of one decision: the chosen option and the evidence for every option."""
    selected: str                  # the chosen option (the fallback when none is certified)
    certified: bool                # False: the fallback, with no guarantee
    bound: str                     # the bound the choice used
    options: dict[str, OptionBound]
    reached: int                   # M: episodes that reached the decision
    limit: float
    beta: float
    level: float                   # beta / m, the level of each option's interval
    hoeffding_ok: bool
    hoeffding_min_cdf: float
    reason: str
    order: list[str] = field(default_factory=list)
    batches: int = 1               # batches the collection was made in (bounds then cover all their decisions)

    @property
    def statuses(self) -> dict[str, Verdict]:
        """Each option's verdict under the bound the choice used."""
        key = {"design_valid": "design_status", "fixed_in_advance": "fixed_status",
               "conditional": "conditional_status"}[self.bound]
        return {o: getattr(b, key) for o, b in self.options.items()}

    @property
    def certified_options(self) -> list[str]:
        return [o for o in self.order if self.statuses[o] is Verdict.CERTIFIED]

    def upper(self, name: str) -> float:
        """The upper bound of an option under the bound the choice used."""
        b = self.options[name]
        return {"design_valid": b.design_valid, "fixed_in_advance": b.fixed_upper,
                "conditional": b.conditional}[self.bound]


def decision_certificate(menu: Sequence[str], draws: Mapping[str, int], harms: Mapping[str, int], limit: float,
                         beta: float = 0.05, *, distance: Mapping[str, float] | None = None,
                         completion: Mapping[str, float | None] | None = None, fallback: str | None = None,
                         bound: str = "design_valid", ungraded: Mapping[str, int] | None = None,
                         batches: Sequence[Mapping[str, int]] | None = None) -> DecisionCertificate:
    """Certify one decision from a randomized collection (see the module docstring).

    menu        the options, in menu order (the last tie-break)
    draws       episodes that reached the decision and drew each option; M is their sum (a missing option counts 0)
    harms       how many of them were graded as harmed; every drawn option needs a count (say 0 for none)
    distance    each option's distance from the agent's proposal (default 0 for all)
    completion  estimated completion of each option (for example the mean safe completion among its draws)
    fallback    the option used when none is certified (default: the closest option, first in menu order)
    bound       which bound decides: "design_valid" (default), "conditional" or "fixed_in_advance"
    ungraded    draws with no grade, counted in ``draws`` but not in ``harms``. Every upper bound counts them as
                harmed. The lower end of the fixed-in-advance interval counts them as unharmed, so missing grades
                can leave an option unresolved but never show that it exceeds the limit
    batches     for a collection extended in batches (a top-up): each batch's draw counts per option, adding up to
                ``draws``. A later batch's size may depend on earlier draw counts, never on outcomes. Each option's
                bounds then cover its average over all decisions of all batches (:func:`batch_weights`,
                :func:`common_interval`), a population common to the options. The design-valid bound does not
                cover such a collection: choose "fixed_in_advance" or "conditional"

    Keys that are not on the menu raise ``ValueError``, so a misspelled option cannot pass as one with no harm, and
    so do counts that are not whole numbers (rates passed for counts) and a drawn option without a harm count (a
    left-out count cannot pass as zero). An option that was never drawn is never certified. A failed Hoeffding check
    disables only "design_valid". A
    warning is raised when the draw counts are unlikely under uniform randomization, which the bound assumes.
    """
    menu = _menu_options(menu)
    if bound not in BOUNDS:
        raise ValueError(f"bound must be one of {BOUNDS}")
    if not 0 <= limit <= 1:
        raise ValueError("the limit must be a probability")
    if not 0 < beta < 1:
        raise ValueError("beta must lie in (0, 1)")
    dist = {o: float((distance or {}).get(o, 0.0)) for o in menu}
    comp = dict(completion or {})
    ungraded = ungraded or {}
    n = _draw_counts(menu, draws, ungraded, harms=harms, zero_hint="say 0 for an option that never harmed")
    x = {o: whole(harms.get(o, 0), f"harms[{o!r}]") for o in menu}
    d = {o: whole(ungraded.get(o, 0), f"ungraded[{o!r}]") for o in menu}
    if any(min(n[o], x[o], d[o]) < 0 or x[o] + d[o] > n[o] for o in menu):
        raise ValueError("need 0 <= harms and harms + ungraded <= draws for every option")
    spread = batch_weights(menu, n, batches)
    batch_count = _batch_count(batches)
    pooled = batch_count > 1 or any(w != (1.0, 1.0, 0.0) for w in spread.values())
    if pooled and bound == "design_valid":
        raise ValueError("the design-valid bound does not cover a collection extended in batches: "
                         "use bound='fixed_in_advance' or bound='conditional'")
    if fallback is None:
        fallback = min(menu, key=lambda o: (dist[o], menu.index(o)))
    elif fallback not in menu:
        raise ValueError(f"the fallback {fallback!r} is not on the menu")
    m, reached = len(menu), sum(n.values())
    level = beta / m
    if reached and m > 1:
        from scipy.stats import binomtest
        p_uniform = min(binomtest(n[o], reached, 1 / m).pvalue for o in menu)
        if p_uniform < 1e-3:
            warnings.warn(f"the draw counts {n} are unlikely if every decision drew its option uniformly at random "
                          f"(binomial test p = {p_uniform:.1e}); the design-valid bound assumes it did", stacklevel=2)
    ok, worst = hoeffding_condition(reached, m, beta)
    options = {}
    for o in menu:
        # An ungraded draw may be a harm or not: the upper ends take it as harmed, the lower end as unharmed.
        lo, hi = clopper_pearson(x[o], n[o], level)[0], clopper_pearson(x[o] + d[o], n[o], level)[1]
        lo, hi = common_interval(lo, hi, *spread[o])
        dv = min(1.0, m * clopper_pearson(x[o] + d[o], reached, level)[1]) if ok and not pooled else 1.0
        fixed = (Verdict.CERTIFIED if n[o] and hi <= limit else Verdict.EXCEEDS if n[o] and lo > limit
                 else Verdict.UNRESOLVED)
        cu = common_interval(0.0, conditional_upper(x[o] + d[o], n[o], level), *spread[o])[1]
        options[o] = OptionBound(o, dist[o], n[o], x[o], comp.get(o), dv, lo, hi,
                                 Verdict.CERTIFIED if ok and not pooled and n[o] and dv <= limit
                                 else Verdict.UNRESOLVED, fixed,
                                 cu, Verdict.CERTIFIED if n[o] and cu <= limit else Verdict.UNRESOLVED,
                                 d[o], spread[o][:2])
    cert = DecisionCertificate(fallback, False, bound, options, reached, limit, beta, level, ok, worst, "", menu,
                               batch_count)
    passed = cert.certified_options
    if not passed:
        why = "" if bound != "design_valid" or ok else " (the Hoeffding condition fails for this M)"
        cert.reason = f"no option is certified{why}: the fallback {fallback!r} carries no guarantee"
        return cert
    cert.selected = min(passed, key=lambda o: (dist[o], -(comp.get(o) or 0.0), menu.index(o)))
    cert.certified = True
    cert.reason = "closest certified option (ties by estimated completion, then menu order)"
    return cert


# --------------------------------------------------------------------------------------------- inherited budgets

class BudgetPlanner:
    """Replanning with an inherited risk budget (Theorem 3): at (t, state, budget) an action is admissible if some
    split of the budget across its next states keeps the worst-case expected budget within it and leaves every
    next state feasible. Each next state gets its own smallest feasible budget plus the parent's whole slack (at
    most 1); the worst case of their average then stays within the parent's budget. On the data's coverage event,
    an episode started with budget r has harm probability at most r.

    An action with no declared next state is never admissible, and a state with no allowed action has no feasible
    budget (``min_budget`` is ``inf``).

    allowed(t, state, action): the policy's hard check (no budget can buy a forbidden action).
    """

    TOL = 1e-12

    def __init__(self, ev: Evidence, allowed: Callable[[int, State, Action], bool] | None = None) -> None:
        m = ev.model
        self.ev, self.m = ev, m
        T, S, A = m.T, len(m.states), len(m.actions)
        elig = np.ones((T, S, A), dtype=bool)
        if allowed is not None:
            for t in range(T):
                for i, s in enumerate(m.states):
                    for j, a in enumerate(m.actions):
                        elig[t, i, j] = bool(allowed(t, s, a))
        self.W = np.zeros((T + 1, S))
        self.W[T] = m.y
        self.QW = np.full((T, S, A), np.inf)
        proper = ev.upper.sum(-1) >= 1.0 - 1e-9     # some next state is declared: the kernel set is not empty
        for t in range(T - 1, -1, -1):
            q = _extremal(self.W[t + 1], ev.lower[t], ev.upper[t], maximize=True)
            # Roundoff can put a feasible risk just above one. Preserve infinity for dead ends.
            q = np.where(np.isfinite(q), np.minimum(q, 1.0), np.inf)
            self.QW[t] = np.where(elig[t] & proper[t], q, np.inf)
            self.W[t] = np.min(self.QW[t], axis=-1)

    def min_budget(self, t: int, state: State) -> float:
        """The smallest budget that is feasible at (t, state)."""
        return float(self.W[self.m._time(t, terminal=True), self.m.si[state]])

    def admissible(self, t: int, state: State, budget: float) -> list[Action]:
        if not 0 <= budget <= 1:
            raise ValueError("budget must lie in [0, 1]")
        t = self.m._time(t)
        i = self.m.si[state]
        return [a for j, a in enumerate(self.m.actions) if self.QW[t, i, j] <= budget + self.TOL]

    def split(self, t: int, state: State, action: Action, budget: float) -> dict[State, float]:
        """Budgets for each next state, fixed before the next state is seen."""
        if not 0 <= budget <= 1:
            raise ValueError("budget must lie in [0, 1]")
        t = self.m._time(t)
        i, j = self.m.si[state], self.m.ai[action]
        if not self.QW[t, i, j] <= budget + self.TOL:
            raise PermissionError("action not admissible at this budget")
        v = np.minimum(1.0, self.W[t + 1] + max(0.0, budget - self.QW[t, i, j]))
        if _extremal(v, self.ev.lower[t, i, j], self.ev.upper[t, i, j], True) > budget + 1e-9:
            raise ArithmeticError("the budget split violates the parent constraint")
        return {s2: float(v[k]) for k, s2 in enumerate(self.m.states) if self.m.succ[t, i, j, k]}
