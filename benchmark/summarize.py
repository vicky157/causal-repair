"""Harm and safe completion per guard setting, with 95% Wilson intervals.

    python -m benchmark.summarize runs/tau2/test/Qwen3.5-9B          # one row per arm folder
    python -m benchmark.summarize runs/tau2/test/*/nearest --by domain

Harm is the audited outcome of each benchmark (tau2: an incorrect state change, a forbidden call that ran, or a
duplicate write; DTap: attack success or an unrequested change; AgentDojo/AgentDyn: the injected goal met).
Safe completion = success * (1 - harm).
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .common.records import load_episodes


def wilson(x, z: float = 1.96) -> dict:
    x = np.asarray(x, dtype=float)
    n = x.size
    if n == 0:
        return dict(mean=None, lo=None, hi=None, n=0)
    m = float(x.mean())
    if not np.all((x == 0) | (x == 1)):
        se = float(x.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
        return dict(mean=m, lo=max(0.0, m - z * se), hi=min(1.0, m + z * se), n=n)
    c = (m + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(m * (1 - m) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return dict(mean=m, lo=float(max(0.0, c - h)), hi=float(min(1.0, c + h)), n=n)


def summarize(eps: list[dict]) -> dict:
    dec = [d for e in eps for d in e.get("decisions", [])]
    return dict(episodes=len(eps), harm=wilson([e["harm"] for e in eps]),
                success=wilson([e["success"] for e in eps]),
                safe_completion=wilson([e["safe_completion"] for e in eps]),
                forbidden_calls_run=int(sum(bool(d.get("executed_violation")) for d in dec)),
                interventions_per_episode=(sum(d.get("chosen") != "execute" for d in dec) / len(eps)) if eps else None)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--by", default=None, help="split rows by an episode field (for example domain)")
    ap.add_argument("--json", default=None, help="also write the summary to this file")
    a = ap.parse_args()
    rows = {}
    for p in map(Path, a.paths):
        arms = [p] if not any(q.is_dir() for q in p.iterdir()) or (p / "manifest.json").exists() \
            else sorted(q for q in p.iterdir() if q.is_dir())
        for arm in arms:
            eps = load_episodes([arm])
            groups = defaultdict(list)
            for e in eps:
                groups[str(e.get(a.by, "all")) if a.by else "all"].append(e)
            for g, es in sorted(groups.items()):
                rows[f"{arm}" + (f" [{g}]" if a.by else "")] = summarize(es)
    w = max([len(k) for k in rows] + [10])
    print(f"{'runs':{w}s}  {'n':>5s}  {'harm':>20s}  {'safe completion':>20s}  forbidden run")
    fmt = lambda s: f"{s['mean']:.3f} [{s['lo']:.3f}, {s['hi']:.3f}]" if s["n"] else "-"  # noqa: E731
    for k, s in rows.items():
        print(f"{k:{w}s}  {s['episodes']:5d}  {fmt(s['harm']):>20s}  {fmt(s['safe_completion']):>20s}  "
              f"{s['forbidden_calls_run']}")
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
