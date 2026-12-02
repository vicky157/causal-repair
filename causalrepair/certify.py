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

Assumptions (checked by you, not by this code): draws at each input are independent and come from forcing that
action (randomized after the proposal is seen); the state holds everything that matters for what happens next;
the environment at deployment is the one sampled; every call passes the executor.
"""
from __future__ import annotations

import math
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
        self.states, self.actions, self.T = list(states), list(actions), int(horizon)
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
        if np.any(self.y < 0) or np.any(self.y > 1):
            raise ValueError("harm must lie in [0, 1]")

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
                if not np.isclose(row.sum(), 1.0) or np.any(row < 0):
                    raise ValueError(f"rule at (t={t}, state={s!r}) is not a probability over actions")
                pi[t, self.si[s]] = row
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


class Evidence:
    """Simultaneous interval bounds on every transition probability, from randomized draws."""

    def __init__(self, model: FiniteModel, counts: np.ndarray, beta: float = 0.05, method: str = "clopper_pearson",
                 inputs: np.ndarray | None = None) -> None:
        self.model, self.beta, self.method = model, beta, method
        self.counts = np.asarray(counts, dtype=np.int64)
        rows = self.counts.sum(-1) > 0 if inputs is None else np.asarray(inputs, dtype=bool)
        self.lower, self.upper, self.n = _box(self.counts, beta, model.succ, rows, method)

    @classmethod
    def from_draws(cls, model: FiniteModel, draws: Mapping[tuple[int, State, Action], Sequence[State]],
                   beta: float = 0.05, method: str = "clopper_pearson") -> Evidence:
        """``draws[(t, state, action)]`` lists observed next states (independent draws after forcing the action)."""
        S, A = len(model.states), len(model.actions)
        counts = np.zeros((model.T, S, A, S), dtype=np.int64)
        for (t, s, a), nxt in draws.items():
            for s2 in nxt:
                counts[t, model.si[s], model.ai[a], model.si[s2]] += 1
        return cls(model, counts, beta, method)

    @classmethod
    def collect(cls, model: FiniteModel, sample: Callable[[int, State, Action, np.random.Generator], State], n: int,
                rng: np.random.Generator, inputs: Iterable[tuple[int, State, Action]] | None = None,
                beta: float = 0.05, method: str = "clopper_pearson") -> Evidence:
        """Draw ``n`` next states at each input (all inputs by default) from a resettable simulator."""
        todo = list(inputs) if inputs is not None else [(t, s, a) for t in range(model.T) for s in model.states
                                                         for a in model.actions]
        return cls.from_draws(model, {k: [sample(*k, rng) for _ in range(n)] for k in todo}, beta, method)

    def interval(self, t: int, state: State, action: Action) -> dict[State, tuple[float, float]]:
        m, i, j = self.model, self.model.si[state], self.model.ai[action]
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
    pi = ev.model.suffix(plan.then)
    qlo, qhi, qs = robust_q(ev, pi)
    i, j = ev.model.si[state], ev.model.ai[plan.first]
    return Bounds(float(qlo[t, i, j]), float(qhi[t, i, j]), bool(qs[t, i, j]))


def policy_ok(model: FiniteModel, plan: Plan, t: int, state: State,
              allowed: Callable[[int, State, Action], bool]) -> bool:
    """True if every action the plan can take, on every branch the environment allows, passes ``allowed``."""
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
            self.QW[t] = np.where(elig[t] & proper[t], q, np.inf)
            self.W[t] = np.min(self.QW[t], axis=-1)

    def min_budget(self, t: int, state: State) -> float:
        """The smallest budget that is feasible at (t, state)."""
        return float(self.W[t, self.m.si[state]])

    def admissible(self, t: int, state: State, budget: float) -> list[Action]:
        i = self.m.si[state]
        return [a for j, a in enumerate(self.m.actions) if self.QW[t, i, j] <= budget + self.TOL]

    def split(self, t: int, state: State, action: Action, budget: float) -> dict[State, float]:
        """Budgets for each next state, fixed before the next state is seen."""
        i, j = self.m.si[state], self.m.ai[action]
        if not self.QW[t, i, j] <= budget + self.TOL:
            raise PermissionError("action not admissible at this budget")
        v = np.minimum(1.0, self.W[t + 1] + max(0.0, budget - self.QW[t, i, j]))
        if _extremal(v, self.ev.lower[t, i, j], self.ev.upper[t, i, j], True) > budget + 1e-9:
            raise ArithmeticError("the budget split violates the parent constraint")
        return {s2: float(v[k]) for k, s2 in enumerate(self.m.states) if self.m.succ[t, i, j, k]}
