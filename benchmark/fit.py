"""Fit a learned guard from collection episodes (arm ``collect``) and freeze it.

    python -m benchmark.fit runs/tau2/collect/Qwen3.5-9B/collect --pooled runs/tau2/collect \\
        --per-domain --boot 200 --out artifacts/tau2/Qwen3.5-9B.json

Both rules are fitted into one file: the risk-limited rule (arm ``learned``) and the matched-harm rule (arm
``matched``). ``--pooled`` first fits on a larger set (the paper: all five agents' logs) and uses it where the
agent's own logs are too thin. The paper's settings: ``--per-domain`` on tau2 and DTap, ``--min-n 8``,
``--boot 200``. Fit once, before any test episode is run; never refit on test data.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from causalrepair import Artifact

from .common.records import load_episodes


def fit(paths, *, pooled=None, per_domain=False, min_n=8, iters=4, boot=0, seed=0, once=None) -> Artifact:
    eps = load_episodes(paths)
    if not eps:
        raise SystemExit(f"no scored episodes under {[str(p) for p in paths]}")
    if any(e.get("mode") != "collect" for e in eps):
        raise SystemExit("fit only on episodes of arm 'collect' (randomized with exact probabilities)")
    back = None
    if pooled:
        pool = load_episodes(pooled)
        pool = [e for e in pool if e.get("mode") == "collect"]
        back = Artifact.fit(pool, per_domain=per_domain, min_n=min_n, iters=iters, seed=seed)
    art = Artifact.fit(eps, per_domain=per_domain, min_n=min_n, iters=iters, pooled=back, boot=boot, seed=seed)
    seen = Counter(tuple(e.get("once", ["verify_first"])) for e in eps)
    art.meta.update(once=list(once) if once else list(seen.most_common(1)[0][0]), episodes_fitted=len(eps),
                    pooled_episodes=len(pool) if pooled else 0, sources=[str(p) for p in paths],
                    frozen_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    return art


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("episodes", nargs="+", help="files or folders of collection episodes")
    ap.add_argument("--out", required=True)
    ap.add_argument("--pooled", nargs="*", default=None, help="episodes for the pooled backup fit")
    ap.add_argument("--per-domain", action="store_true", help="one risk limit per domain")
    ap.add_argument("--min-n", type=int, default=8)
    ap.add_argument("--iters", type=int, default=4)
    ap.add_argument("--boot", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--once", default=None, help="interventions offered once per tool (default: as collected)")
    ap.add_argument("--force", action="store_true", help="overwrite an existing (frozen) artifact")
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists() and not a.force:
        raise SystemExit(f"{out} exists (frozen); pass --force to overwrite")
    art = fit(a.episodes, pooled=a.pooled, per_domain=a.per_domain, min_n=a.min_n, iters=a.iters, boot=a.boot,
              seed=a.seed, once=a.once.split(",") if a.once else None)
    out.parent.mkdir(parents=True, exist_ok=True)
    art.save(out)
    m = art.meta
    print(f"{out}: {m['episodes_fitted']} episodes | nearest {json.dumps(m.get('predicted_nearest', {}).get('harm'))}"
          f" | risk-limited {m.get('deployed')} | matched {m.get('matched', {}).get('deployed')}")


if __name__ == "__main__":
    main()
