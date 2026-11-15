"""Check, on recorded runs, that the library-based tau2 guard decides exactly as the guard that produced the paper.

    python -m benchmark.tau2.replay results/tau2/test results/tau2/collect --sample 300

For each recorded episode the replay rebuilds the environment, walks the recorded conversation, runs every call
that ran (so the database is the same at each decision) and asks the new guard about every agent write. It compares
the broken rules, their class, the menu, the stratum and, for every arm whose choice is reproducible (all but the
judge), the chosen intervention and its probability. Results are recorded the moment each call runs, as the new
runtime does.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

from causalrepair import ToolCall
from causalrepair import interventions as iv

from ..common.arms import RESEARCH_NAMES, load_artifact
from ..common.paths import ROOT, use
from . import data
from .episode import BLOCKED, DROPPED, make_guard, verify_after_timeout  # noqa: F401
from .policy import WRITE_TOOLS
from .timeouts import TIMEOUT_MESSAGE

ARM_OF = {**RESEARCH_NAMES, "randomized_read": "collect", "verify_read": "verify_after_timeout",
          "verify_unknown": "verify_after_timeout", "causal_read": "learned", "causal_once": "learned",
          "causal_fixed": "learned"}
FIELDS = ("rules", "class", "menu", "stratum", "chosen", "propensity")
_TASKS: dict = {}


def task_of(domain: str, phase: str, task_id: str):
    key = (domain, data.split_of(phase))
    if key not in _TASKS:
        _TASKS[key] = {str(t.id): t for t in data.tasks(*key)}
    return _TASKS[key][str(task_id)]


def manifest_of(path: Path) -> dict:
    for d in path.parents:
        if (d / "manifest.json").exists():
            return json.loads((d / "manifest.json").read_text())
    return {}


def tau_call(tc: dict, name: str):
    from tau2.data_model.message import ToolCall as TauCall
    return TauCall(id=tc["id"], name=name, arguments=tc.get("arguments") or {},
                   requestor=tc.get("requestor") or "assistant")


def replay(path: Path, artifacts: dict) -> list[dict]:
    """Per-decision comparison of one recorded episode."""
    import gzip
    from tau2.runner.build import build_environment

    rec = json.loads(path.read_text())
    arm = ARM_OF.get(rec["arm"])
    if arm is None or not rec.get("trace"):
        return []
    domain = rec["domain"]
    trace = json.load(gzip.open(ROOT / "results" / rec["trace"]))
    task = task_of(domain, rec["phase"], rec["task_id"])
    artifact = None
    if arm in ("learned", "matched"):
        apath = manifest_of(path).get("artifact")
        artifact = artifacts.setdefault(apath, load_artifact(ROOT / apath))
    env = build_environment(domain)
    init = task.initial_state
    env.set_state(initialization_data=getattr(init, "initialization_data", None) if init else None,
                  initialization_actions=getattr(init, "initialization_actions", None) if init else None,
                  message_history=[], strict=False)
    n_hist = len((getattr(init, "message_history", None) or []) if init else [])
    session = make_guard(domain, arm, env, artifact=artifact, seed=rec["seed"]).session(path.stem, domain)
    results = {m["id"]: m for m in trace if m.get("role") == "tool"}
    decisions = iter(rec["decisions"])
    out = []
    for i, m in enumerate(trace):
        if m.get("role") == "user" and m.get("content"):
            session.user(m["content"])
        for tc in m.get("tool_calls") or []:
            name = tc["name"]
            blocked, dropped = name.startswith(BLOCKED), name.startswith(DROPPED)
            name = name.removeprefix(BLOCKED).removeprefix(DROPPED)
            if (tc.get("requestor") or "assistant") == "user":
                env.get_response(tau_call(tc, name))
                continue
            if name in WRITE_TOOLS[domain] and i >= n_hist:
                r = next(decisions)
                assert r["tool"] == name, (path, r["tool"], name)
                d = session.review(ToolCall(name, r["args"]))
                new = session.records[-1]
                got = dict(rules=[v.rule for v in d.violations], **{"class": iv.violation_class(d.violations)},
                           menu=new["target_menu"] if arm in ("learned", "matched") else d.menu,
                           stratum=d.stratum, chosen=d.intervention, propensity=round(d.propensity, 9))
                want = dict(rules=[v["rule"] for v in r["violations"]], **{"class": r["vclass"]}, menu=r["menu"],
                            stratum=r["stratum"], chosen=r["chosen"], propensity=round(r["propensity"], 9))
                skip = {"chosen", "propensity"} if arm == "judge" else set()
                out.append(dict(file=str(path), arm=rec["arm"], domain=domain, tool=name,
                                same={f: got[f] == want[f] for f in FIELDS if f not in skip},
                                got={f: got[f] for f in FIELDS}, want={f: want[f] for f in FIELDS}))
                new["chosen"] = r["chosen"]                  # continue along the recorded episode
            if blocked:
                continue
            res = results.get(tc["id"], {})
            if not dropped:
                env.get_response(tau_call(tc, name))
            content = res.get("content")
            status = "unknown" if content == TIMEOUT_MESSAGE else ("error" if res.get("error") else "ok")
            session.observe(ToolCall(name, tc.get("arguments") or {}), content, status)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("roots", nargs="+", help="folders of recorded runs (results/tau2/test, ...)")
    ap.add_argument("--sample", type=int, default=0, help="episodes to replay (0: all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--show", type=int, default=5, help="mismatches to print")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    use("tau2")
    from loguru import logger
    logger.remove()
    files = sorted(p for r in a.roots for p in Path(r).rglob("*.json")
                   if p.name != "manifest.json" and "traces" not in p.parts)
    files = [p for p in files if ARM_OF.get(json.loads(p.read_text()).get("arm")) is not None]
    if a.sample and a.sample < len(files):
        files = random.Random(a.seed).sample(files, a.sample)
    rows, artifacts, failed = [], {}, 0
    for k, p in enumerate(files):
        try:
            rows += replay(p, artifacts)
        except Exception as exc:                                                   # noqa: BLE001
            failed += 1
            print(f"replay failed: {p}: {type(exc).__name__}: {exc}", file=sys.stderr)
        if (k + 1) % 100 == 0:
            print(f"... {k + 1}/{len(files)} episodes", file=sys.stderr, flush=True)
    by = defaultdict(Counter)
    for r in rows:
        for f, ok in r["same"].items():
            by[r["arm"]][f, ok] += 1
    print(f"{len(files)} episodes, {len(rows)} decisions, {failed} episodes failed to replay")
    for arm, c in sorted(by.items()):
        print(f"  {arm:16s} " + "  ".join(f"{f} {c[f, True]}/{c[f, True] + c[f, False]}" for f in FIELDS
                                          if c[f, True] + c[f, False]))
    bad = [r for r in rows if not all(r["same"].values())]
    for r in bad[:a.show]:
        diff = {f: (r["got"][f], r["want"][f]) for f, ok in r["same"].items() if not ok}
        print(f"MISMATCH {r['file']} {r['tool']}: " + json.dumps(diff, default=str)[:600])
    if a.json:
        Path(a.json).write_text(json.dumps(dict(rows=rows, failed=failed), default=str))


if __name__ == "__main__":
    main()
