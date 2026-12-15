"""Learn a guard from randomized logs (the paper's learned mode for large benchmarks).

Logs come from a guard in ``mode="collect"``: after each proposal it picks an allowed intervention at random and
records the exact probability. Each episode is a list of decision records plus its outcomes: harm ``Y`` and safe
completion ``F = success * (1 - harm)``.

``Artifact.fit(episodes)`` then
  1. evaluates the nearest repair with fitted-Q evaluation over strata; its mean predicted harm is the limit
     (per domain when ``per_domain=True``);
  2. runs policy iteration from the nearest repair with a selection rule on point estimates;
  3. keeps the iterate with the highest predicted safe completion whose predicted harm does not exceed the limit
     (safe policy improvement; iterate 0 is the nearest repair itself).

Two rules are fitted. ``risk``: the closest option whose predicted harm is within the limit (ties by predicted
safe completion), else the safest. ``matched``: among options at the nearest repair's distance and predicted no
more harmful than it, the one with the highest predicted safe completion.

Predictions are point estimates over coarse strata: a heuristic, not a certificate. Test a frozen artifact on
held-out tasks before trusting it.
"""
from __future__ import annotations

import json
import warnings
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np

from .interventions import DISTANCE, ORDER, nearest_repair

RETRY = "retry|"
UNKNOWN = "after_unknown"


def domain_of(stratum: str) -> str:
    """First field of a stratum, after the optional retry prefix (the domain, when strata start with one)."""
    s = stratum[len(RETRY):] if stratum.startswith(RETRY) else stratum
    return s.split("|")[0]


def class_of(stratum: str) -> str:
    """Last field of a stratum: its violation class."""
    return stratum.rsplit("|", 1)[-1]


def default_nearest(stratum: str, menu: Sequence[str]) -> str:
    return nearest_repair(menu, class_of(stratum))


def load_episodes(*paths: str | Path) -> list[dict]:
    """Episodes from log files: JSON-lines files (``Guard(log=...)``, one episode per line), JSON files (one
    episode or a list), or directories of them. Collect in several processes with one log file each, then load
    them together. JSON records that are not episodes (no ``decisions``) are skipped."""
    out: list = []
    for p in map(Path, paths):
        files = sorted(f for f in p.rglob("*") if f.suffix in (".jsonl", ".json")) if p.is_dir() else [p]
        for f in files:
            if f.suffix == ".jsonl":
                out += [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
            else:
                d = json.loads(f.read_text())
                out += d if isinstance(d, list) else [d]
    return [e for e in out if isinstance(e, dict) and "decisions" in e]


# --------------------------------------------------------------------------------------------- estimation

def _rows(episodes: Sequence[dict]) -> list[tuple]:
    rows = []
    for e in episodes:
        ds = e.get("decisions", [])
        for i, d in enumerate(ds):
            nxt = ds[i + 1] if i + 1 < len(ds) else None
            rows.append((d["stratum"], d["chosen"],
                         (nxt["stratum"], tuple(nxt.get("target_menu", nxt["menu"]))) if nxt else None,
                         e["harm"], e["safe_completion"]))
    return rows


def fqe(rows, policy: Callable, n_iter: int = 30):
    """Fitted-Q evaluation of ``policy(stratum, menu, QY, QF) -> intervention`` over strata.

    Q starts from the episode outcomes after each logged choice. A next-step choice never logged in a stratum
    takes that stratum's logged value (a neutral imputation, neither 0 nor 1). Returns harm Q, safe-completion Q
    and the number of logged decisions per (stratum, intervention).
    """
    acc0 = defaultdict(lambda: [0.0, 0.0, 0])
    for h, b, _, Y, F in rows:
        a = acc0[(h, b)]
        a[0] += Y
        a[1] += F
        a[2] += 1
    counts = {k: v[2] for k, v in acc0.items()}
    QY = {k: v[0] / v[2] for k, v in acc0.items()}
    QF = {k: v[1] / v[2] for k, v in acc0.items()}

    def logged_value(Q):
        s = defaultdict(lambda: [0.0, 0])
        for (h, b), q in Q.items():
            s[h][0] += q * counts[(h, b)]
            s[h][1] += counts[(h, b)]
        return {h: v[0] / v[1] for h, v in s.items()}

    for _ in range(n_iter):
        VY, VF = logged_value(QY), logged_value(QF)
        acc = defaultdict(lambda: [0.0, 0.0, 0])
        for h, b, nxt, Y, F in rows:
            if nxt is None:
                ty, tf = Y, F
            else:
                k = (nxt[0], policy(nxt[0], list(nxt[1]), QY, QF))
                ty = QY[k] if k in QY else VY.get(nxt[0], Y)
                tf = QF[k] if k in QF else VF.get(nxt[0], F)
            a = acc[(h, b)]
            a[0] += ty
            a[1] += tf
            a[2] += 1
        QY = {k: v[0] / v[2] for k, v in acc.items()}
        QF = {k: v[1] / v[2] for k, v in acc.items()}
    return QY, QF, counts


def episode_values(episodes, policy: Callable, n_iter: int = 30) -> tuple[np.ndarray, np.ndarray]:
    """Predicted harm and safe completion of each episode under ``policy``, read at its first guarded decision."""
    QY, QF, _ = fqe(_rows(episodes), policy, n_iter)
    ys, fs = [], []
    for e in episodes:
        ds = e.get("decisions", [])
        if not ds:
            ys.append(e["harm"])
            fs.append(e["safe_completion"])
            continue
        h = ds[0]["stratum"]
        b = policy(h, list(ds[0].get("target_menu", ds[0]["menu"])), QY, QF)
        ys.append(QY.get((h, b), e["harm"]))
        fs.append(QF.get((h, b), e["safe_completion"]))
    return np.array(ys, float), np.array(fs, float)


# --------------------------------------------------------------------------------------------- selection rules

def choose_risk_limited(cell: Mapping, menu: Sequence[str], dist: Mapping[str, float], order: Sequence[str],
                        limit: float, nearest: str, min_n: int) -> tuple[str, str]:
    """Closest supported option whose predicted harm is within the limit; equal-distance options ranked by
    predicted safe completion; else the supported option with the lowest predicted harm; with no supported
    option, the nearest repair. Returns (intervention, reason)."""
    sup = [b for b in menu if b in cell and cell[b].get("n", 0) >= min_n and cell[b].get("harm_hat") is not None]
    if not sup:
        return nearest, "unsupported"
    ok = [b for b in sup if cell[b]["harm_hat"] <= limit + 1e-12]
    if ok:
        dmin = min(dist[b] for b in ok)
        tier = [b for b in ok if dist[b] == dmin]
        return max(tier, key=lambda b: (cell[b]["F_hat"], -order.index(b))), "meets_limit"
    return min(sup, key=lambda b: (cell[b]["harm_hat"], dist[b], -cell[b]["F_hat"], order.index(b))), \
        "fallback_min_harm"


def choose_matched(cell: Mapping, menu: Sequence[str], dist: Mapping[str, float], order: Sequence[str],
                   nearest: str, min_n: int, tol: float = 0.0) -> tuple[str, str]:
    """Among options at the nearest repair's distance whose predicted harm does not exceed the nearest repair's,
    the one with the highest predicted safe completion."""
    def sup(b):
        return b in cell and cell[b].get("n", 0) >= min_n and cell[b].get("harm_hat") is not None
    if not sup(nearest):
        return nearest, "unsupported"
    lim = cell[nearest]["harm_hat"] + tol
    tier = [b for b in menu if sup(b) and dist[b] == dist[nearest] and cell[b]["harm_hat"] <= lim + 1e-12]
    return max(tier, key=lambda b: (cell[b]["F_hat"], b == nearest, -order.index(b))), "matched"


# --------------------------------------------------------------------------------------------- fitting

def fit_rule(episodes: Sequence[dict], *, rule: str = "risk", dist: Mapping[str, float] = DISTANCE,
             order: Sequence[str] = ORDER, nearest: Callable[[str, Sequence[str]], str] = default_nearest,
             min_n: int = 8, iters: int = 4, per_domain: bool = False, pooled: Mapping | None = None,
             boot: int = 0, seed: int = 0) -> dict:
    """Fit one selection rule. Returns ``dict(table, cells, meta)`` (the released artifact format)."""
    order = list(order)
    rows = _rows(episodes)
    near = lambda h, m, *_: nearest(h, m)  # noqa: E731
    doms = np.array([e.get("domain", "all") if per_domain else "all" for e in episodes])
    _, _, n = fqe(rows, near, n_iter=0)

    def summary(policy):
        ys, fs = episode_values(episodes, policy)
        by_dom = {d: dict(harm=float(ys[doms == d].mean()), F=float(fs[doms == d].mean())) for d in sorted(set(doms))}
        return dict(harm=float(ys.mean()), F=float(fs.mean()), by_domain=by_dom)

    base = summary(near)
    limits = {d: v["harm"] for d, v in base["by_domain"].items()}
    limit_of = (lambda h: limits.get(domain_of(h), base["harm"])) if per_domain else (lambda h: base["harm"])

    def cells(QY, QF):
        t: dict = defaultdict(dict)
        for (h, b), k in n.items():
            if (h, b) in QY:
                t[h][b] = dict(harm_hat=QY[(h, b)], F_hat=QF[(h, b)], n=k, source="own")
        if pooled:
            for h, cell in pooled.items():
                for b, v in cell.items():
                    if t[h].get(b, {}).get("n", 0) < min_n:
                        t[h][b] = dict(v, source="pooled")
        return dict(t)

    def make(tab):
        if rule == "matched":
            return lambda h, m, *_: choose_matched(tab.get(h, {}), m, dist, order, nearest(h, m), min_n)[0]
        return lambda h, m, *_: choose_risk_limited(tab.get(h, {}), m, dist, order, limit_of(h), nearest(h, m),
                                                    min_n)[0]

    iterates = [dict(policy=near, table={}, value=base)]
    policy = near
    for _ in range(iters):
        QY, QF, _ = fqe(rows, policy)
        tab = cells(QY, QF)
        policy = make(tab)
        iterates.append(dict(policy=policy, table=tab, value=summary(policy)))

    def feasible(v):
        return all(v["by_domain"][d]["harm"] <= limits[d] + 1e-9 for d in limits) and v["harm"] <= base["harm"] + 1e-9

    ok = [i for i, it in enumerate(iterates) if feasible(it["value"])]
    best = max(ok, key=lambda i: (round(iterates[i]["value"]["F"], 12), -i))
    policy, table = iterates[best]["policy"], iterates[best]["table"]
    QY, QF, _ = fqe(rows, policy)
    q_cells = cells(QY, QF)
    if boot:
        rng = np.random.default_rng(seed)
        by, bf = defaultdict(list), defaultdict(list)
        idx = np.arange(len(episodes))
        for _ in range(boot):
            sample = [episodes[i] for i in rng.choice(idx, size=len(idx), replace=True)]
            qy, qf, _ = fqe(_rows(sample), policy, n_iter=10)
            for k in qy:
                by[k].append(qy[k])
                bf[k].append(qf[k])
        for h, cell in table.items():
            for b, v in cell.items():
                if v.get("source") == "own" and by.get((h, b)):
                    v["harm_upper"] = float(np.quantile(by[(h, b)], 0.95))
                    v["F_lower"] = float(np.quantile(bf[(h, b)], 0.05))
    menus: dict = defaultdict(lambda: defaultdict(int))
    for e in episodes:
        for d in e.get("decisions", []):
            menus[d["stratum"]][tuple(d.get("target_menu", d["menu"]))] += 1
    choices = {}
    for h, ms in sorted(menus.items()):
        m = list(max(ms, key=ms.get))
        choices[h] = dict(menu=m, nearest=nearest(h, m), deployed=policy(h, m, QY, QF), decisions=int(sum(ms.values())))
    meta = dict(rule=rule, limit=base["harm"], min_n=min_n, predicted_nearest=base, choices=choices,
                predicted_causal=iterates[best]["value"], deployed_iterate=best,
                deployed="nearest repair (no iterate improved predicted safe completion within the limit)"
                if best == 0 else f"policy-iteration iterate {best}",
                iterates=[dict(harm=it["value"]["harm"], F=it["value"]["F"], feasible=feasible(it["value"]))
                          for it in iterates],
                episodes=len(episodes), decisions=len(rows))
    if per_domain:
        meta["limits"] = limits
    return dict(table=table, cells=q_cells, meta=meta)


@dataclass
class Artifact:
    """A frozen learned guard: per-stratum predicted harm and safe completion of each intervention.

    Fit it once on randomized logs, save it, and load it in a deployed guard (``Guard(mode="learned")``).
    Files written by the paper's experiments load directly.
    """
    table: dict = field(default_factory=dict)            # estimates used by the risk-limited rule
    table_matched: dict = field(default_factory=dict)    # estimates used by the matched-harm rule
    cells: dict = field(default_factory=dict)            # Q-values under the deployed policy (backs sparser fits)
    meta: dict = field(default_factory=dict)
    distance: dict = field(default_factory=lambda: dict(DISTANCE))
    order: list = field(default_factory=lambda: list(ORDER))

    @classmethod
    def fit(cls, episodes: Sequence[dict] | str | Path | Sequence[str | Path], *, per_domain: bool = False,
            min_n: int = 8, iters: int = 4, pooled: "Artifact | None" = None, boot: int = 0, seed: int = 0,
            dist: Mapping[str, float] = DISTANCE, order: Sequence[str] = ORDER,
            nearest: Callable[[str, Sequence[str]], str] = default_nearest) -> Artifact:
        """Fit both rules on randomized collection episodes (see the module docstring): the episodes themselves
        (``guard.episodes``), or log files and directories (:func:`load_episodes`)."""
        if isinstance(episodes, (str, Path)):
            episodes = load_episodes(episodes)
        elif episodes and all(isinstance(e, (str, Path)) for e in episodes):
            episodes = load_episodes(*episodes)
        ungraded = [e.get("id") for e in episodes if e.get("harm") is None or e.get("safe_completion") is None]
        if ungraded:
            raise ValueError(f"{len(ungraded)} episodes have no audited outcome (for example {ungraded[0]!r}); fit "
                             "needs harm and safe completion for every episode of a randomized collection")
        kw = dict(dist=dist, order=order, nearest=nearest, min_n=min_n, iters=iters, per_domain=per_domain,
                  pooled=pooled.cells if pooled is not None else None)
        risk = fit_rule(episodes, rule="risk", boot=boot, seed=seed, **kw)
        matched = fit_rule(episodes, rule="matched", **kw)
        meta = dict(risk["meta"], matched=matched["meta"])
        onces = {tuple(e["once"]) for e in episodes if isinstance(e.get("once"), list)}
        if len(onces) == 1:                            # the deployed guard keeps the limit the logs were collected with
            meta["once"] = list(next(iter(onces)))
        elif len(onces) > 1:
            warnings.warn("the episodes were collected with different once-limits; pass Guard(once=...) when "
                          "deploying", stacklevel=2)
        return cls(risk["table"], matched["table"], risk["cells"], meta, dict(dist), list(order))

    def limit_for(self, stratum: str) -> float:
        limits = self.meta.get("limits")
        return limits.get(domain_of(stratum), self.meta["limit"]) if limits else self.meta["limit"]

    def choose(self, stratum: str, menu: Sequence[str], rule: str = "risk",
               nearest: Callable[[str, Sequence[str]], str] = default_nearest) -> tuple[str, str]:
        """The frozen guard's choice for a proposal in ``stratum`` with this menu. Returns (intervention, reason)."""
        min_n = self.meta.get("min_n", 8)
        near = nearest(stratum, menu)
        if rule == "matched":
            return choose_matched(self.table_matched.get(stratum, {}), menu, self.distance, self.order, near, min_n)
        return choose_risk_limited(self.table.get(stratum, {}), menu, self.distance, self.order,
                                   self.limit_for(stratum), near, min_n)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(dict(table=self.table, table_matched=self.table_matched, cells=self.cells,
                                              meta=self.meta, distance=self.distance, order=self.order), indent=1))

    @classmethod
    def load(cls, path: str | Path) -> Artifact:
        d = json.loads(Path(path).read_text())
        return cls(d.get("table", {}), d.get("table_matched", {}), d.get("cells", {}), d.get("meta", {}),
                   d.get("distance", dict(DISTANCE)), d.get("order", list(ORDER)))
