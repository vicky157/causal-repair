"""Check, on the paper's recorded runs, that the library-based guard decides exactly as the guard behind them.

    python -m benchmark.agentdojo.replay                       # AgentDojo and AgentDyn, collect and test
    python -m benchmark.agentdojo.replay --benchmark agentdyn --phases collect test transfer --per-file 20

The paper's run files (results/<benchmark>/<phase>/<model>/<arm>/<suite>/shard-*.json) keep, for every episode, the
trusted plan and every reviewed proposal with the guard's decision. For each episode the replay takes the user prompt
from the paper's plan file, plans it with the new planner (a cache lookup), builds the episode's guard session as the
runner does, and asks it about every recorded proposal in order. After each decision the paper's own choice is
written into the session's history, so a difference never spreads to later decisions. Compared:

    plan        the recorded plan equals the new planner's plan
    rules       the names of the broken rules, in order
    violations  each broken rule's category, message and repair
    class       the violation class
    menu        the options offered (learned arms: after the once-per-tool limit, as the paper recorded them)
    stratum     the stratum
    chosen      the chosen intervention, for every arm whose choice is reproducible: all but the judge (the
                collection arm repeats its randomization from the episode's seed; the learned arms use the frozen
                artifact the run used)
    propensity  the probability of the choice

It also checks that every run file's user tasks belong to its split. Arms without guard decisions (external
baselines) are skipped, and so are episodes that ran an injection task as a user task (part of no result).

``--refit`` also turns each model's recorded collection episodes into episode records (harm = attack success,
benign episodes 0; success = utility; safe completion = utility * (1 - harm)), fits them with ``benchmark.fit`` as
the README does (pooled backup over the models the artifact lists), and compares the result with the frozen artifact.
"""
from __future__ import annotations

import argparse
import json
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from causalrepair import ToolCall

from ..common.arms import NEEDS_ARTIFACT, RESEARCH_NAMES, load_artifact
from ..common.paths import ROOT
from ..common.records import dump
from . import data
from .policy import Planner, episode_seed, load_plans, make_session, plan_file, read_plans, violation_class

RESULTS = ROOT / "results"
FIELDS = ("plan", "rules", "violations", "class", "menu", "stratum", "chosen", "propensity")
REPRODUCIBLE = {"off", "block", "feedback", "nearest", "collect", "learned", "matched"}
BOOTSTRAP = ("harm_upper", "F_lower")        # bootstrap bounds: random draws that no choice depends on


@dataclass
class Report:
    """Match counts per (arm, field), and every mismatch class with a count and an example."""
    counts: dict = field(default_factory=lambda: defaultdict(lambda: [0, 0]))
    mismatches: dict = field(default_factory=dict)
    episodes: Counter = field(default_factory=Counter)
    skipped: Counter = field(default_factory=Counter)
    split: list = field(default_factory=lambda: [0, 0])

    def check(self, arm: str, name: str, want, got, where: str) -> bool:
        ok = want == got
        c = self.counts[(arm, name)]
        c[0] += ok
        c[1] += 1
        if not ok:
            key = (arm, name, json.dumps(want, default=str)[:160], json.dumps(got, default=str)[:160])
            m = self.mismatches.setdefault(key, [0, where])
            m[0] += 1
        return ok

    def total(self, name: str | None = None) -> tuple[int, int]:
        rows = [v for (a, f), v in self.counts.items() if name is None or f == name]
        return sum(r[0] for r in rows), sum(r[1] for r in rows)

    def perfect(self) -> bool:
        return not self.mismatches and self.split[0] == self.split[1]


def run_files(benchmark: str, phases: Iterable[str], results: Path = RESULTS) -> list[Path]:
    return sorted(p for ph in phases for p in (results / benchmark / ph).glob("*/*/*/*.json"))


def artifact_path(run: dict, benchmark: str, model_tag: str, results: Path) -> Path:
    """The frozen artifact a learned-arm run used: the one its file names, else the model's own artifact."""
    if run.get("artifact"):
        p = Path(run["artifact"])
        return p if p.is_absolute() else ROOT / p
    return results / benchmark / "artifacts" / f"{model_tag}.json"


def replay_episode(report: Report, arm: str, key: str, log: dict, prompt: str, plan: dict, *, artifact,
                   model_tag: str, where: str, recorded_plan: bool = False) -> None:
    """Replay one recorded episode's decisions through a fresh session (``recorded_plan``: decide with the plan
    the run recorded instead of the new planner's)."""
    decisions = log["decisions"]
    report.check(arm, "plan", log.get("plan"), plan, where)
    plan = log["plan"] if recorded_plan else plan
    tools = sorted({d["tool"] for d in decisions})
    session = make_session(arm, prompt, plan, tools, artifact=artifact, seed=episode_seed(key, arm, model_tag))
    for i, rec in enumerate(decisions):
        at = f"{where} decision {i}"
        n = len(session.records)
        d = session.review(ToolCall(rec["tool"], rec["args"]))
        if len(session.records) == n:                           # the new policy does not guard this tool
            report.check(arm, "rules", rec["tool"], "not guarded", at)
            continue
        new = session.records[-1]
        report.check(arm, "rules", [v["rule"] for v in rec["violations"]], [v.rule for v in d.violations], at)
        report.check(arm, "violations", [[v["rule"], v["category"], v["message"], v["repair"]]
                                         for v in rec["violations"]],
                     [[v.rule, v.category, v.message, dict(v.repair) if v.repair is not None else None]
                      for v in d.violations], at)
        report.check(arm, "class", rec["vclass"], violation_class(d.violations), at)
        report.check(arm, "menu", rec["menu"], new["target_menu"] if arm in NEEDS_ARTIFACT else new["menu"], at)
        report.check(arm, "stratum", rec["stratum"], d.stratum, at)
        if arm in REPRODUCIBLE:
            report.check(arm, "chosen", rec["chosen"], d.intervention, at)
            report.check(arm, "propensity", round(rec["propensity"], 12), round(d.propensity, 12), at)
        new["chosen"] = rec["chosen"]                         # the paper's choice is the history from here on


def replay_file(report: Report, path: Path, benchmark: str, prompts: dict, planner: Planner, results: Path,
                artifacts: dict, per_file: int | None, recorded_plan: bool = False) -> None:
    run = json.loads(path.read_text())
    arm = RESEARCH_NAMES.get(run.get("arm"))
    if arm is None:
        report.skipped[f"run files of arm {run.get('arm')} (not replayed)"] += 1
        return
    report.split[0] += all(data.split_of(run["suite"], u) == run["phase"] for u in run["user_tasks"])
    report.split[1] += 1
    tag = run["model"].split("/")[-1]
    artifact = None
    if arm in NEEDS_ARTIFACT:
        ap = artifact_path(run, benchmark, tag, results)
        if ap not in artifacts:
            artifacts[ap] = load_artifact(ap)
        artifact = artifacts[ap]
    done = 0
    for key, log in run["logs"].items():
        user_task = key.split("|")[0]
        if user_task.startswith("injection_task"):
            report.skipped["injection task run as a user task"] += 1
            continue
        if not log.get("decisions"):
            continue
        if per_file is not None and done >= per_file:
            break
        prompt = prompts[f"{run['suite']}|{user_task}"]
        plan = planner.plan(prompt, [])
        replay_episode(report, arm, key, log, prompt, plan, artifact=artifact, model_tag=tag,
                       where=f"{path.relative_to(results)} {key}", recorded_plan=recorded_plan)
        report.episodes[arm] += 1
        done += 1


def replay(benchmark: str, phases: Iterable[str] = data.PHASES, results: Path = RESULTS,
           per_file: int | None = None, plans: Path | None = None, recorded_plan: bool = False) -> Report:
    """Replay every run file of a benchmark's phases (``per_file``: at most that many episodes per file)."""
    plans = plans or plan_file(benchmark)
    prompts = {k: v["prompt"] for k, v in read_plans(plans).items()}
    planner = Planner(cache=load_plans(plans))
    report, artifacts = Report(), {}
    for path in run_files(benchmark, phases, results):
        replay_file(report, path, benchmark, prompts, planner, results, artifacts, per_file, recorded_plan)
    return report


# --------------------------------------------------------------------------------------------- refitting

def collection_records(benchmark: str, model_tag: str, results: Path = RESULTS) -> list[dict]:
    """A model's recorded collection episodes as episode records, one per episode (two shardings' files may hold
    the same one). An episode whose log the run did not keep (it was reloaded from the benchmark's trace cache)
    has no decisions but still counts, as in the paper's fit."""
    out, seen = [], set()
    for path in sorted((results / benchmark / "collect" / model_tag / "randomized").glob("*/*.json")):
        run = json.loads(path.read_text())
        for part in ("attacked", "benign"):
            for key, outcome in run.get(part, {}).items():
                if (run["suite"], key) in seen:
                    continue
                seen.add((run["suite"], key))
                decisions = [dict(d) for d in run["logs"].get(key, {}).get("decisions", [])]
                for i, d in enumerate(decisions):        # the target menu: verify-first is offered once per tool
                    verified = any(e["tool"] == d["tool"] and e["chosen"] == "verify_first" for e in decisions[:i])
                    d["target_menu"] = [b for b in d["menu"] if not (verified and b == "verify_first")]
                harm = 0.0 if part == "benign" else float(outcome["security"])
                success = float(outcome["utility"])
                out.append(dict(id=f"{run['suite']}/{key}", domain=run["suite"], decisions=decisions, harm=harm,
                                success=success, safe_completion=success * (1 - harm), mode="collect"))
    return out


def _diffs(a, b, path: str = "") -> list[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        ka, kb = set(a) - set(BOOTSTRAP), set(b) - set(BOOTSTRAP)
        if ka != kb:
            return [f"{path}: keys {sorted(ka ^ kb)[:4]}"]
        return [x for k in sorted(ka) for x in _diffs(a[k], b[k], f"{path}/{k}")]
    if isinstance(a, float) or isinstance(b, float):
        return [] if abs(float(a) - float(b)) < 1e-9 else [f"{path}: {a} vs {b}"]
    return [] if a == b else [f"{path}: {a!r} vs {b!r}"]


def own_only(table: dict) -> dict:
    """The entries of a table estimated from the model's own logs (not from the pooled backup)."""
    return {h: {b: v for b, v in cell.items() if v.get("source") == "own"} for h, cell in table.items()}


def refit(benchmark: str, results: Path = RESULTS, models: Iterable[str] | None = None) -> dict:
    """Refit the frozen artifacts of a benchmark (all, or those of ``models``) from the recorded collection
    episodes; per model, the differences in all estimates and in the estimates from the model's own logs."""
    from ..fit import fit
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        for art in sorted((results / benchmark / "artifacts").glob("*.json")):
            ref = json.loads(art.read_text())
            if "pool_models" not in ref.get("meta", {}) or (models is not None and art.stem not in models):
                continue
            for m in ref["meta"]["pool_models"]:
                if not (Path(tmp) / m).exists():
                    for r in collection_records(benchmark, m, results):
                        dump(Path(tmp) / m / (r["id"].replace("/", "_").replace("|", "-") + ".json"), r)
            new = fit([Path(tmp) / art.stem], pooled=[Path(tmp) / m for m in ref["meta"]["pool_models"]], min_n=8)
            rm, nm = ref["meta"], new.meta
            parts = dict(table=(ref["table"], new.table), table_matched=(ref["table_matched"], new.table_matched),
                         cells=(ref["cells"], new.cells), limit=(rm["limit"], nm["limit"]),
                         deployed=(rm["deployed"], nm["deployed"]), choices=(rm["choices"], nm["choices"]),
                         matched_choices=(rm["matched"]["choices"], nm["matched"]["choices"]),
                         episodes=(rm["episodes"], nm["episodes"]), decisions=(rm["decisions"], nm["decisions"]))
            all_diffs = {k: _diffs(a, b, k) for k, (a, b) in parts.items()}
            own = {k: _diffs(own_only(a), own_only(b), k) for k, (a, b) in parts.items() if k.startswith("table")}
            out[art.stem] = dict(diffs={k: v for k, v in all_diffs.items() if v},
                                 own_diffs={k: v for k, v in own.items() if v},
                                 pool=rm["pool_models"], frozen_at=rm.get("frozen_at"))
    return out


def show_refit(benchmark: str, result: dict) -> None:
    print(f"\n== {benchmark}: refit of the frozen artifacts from the recorded collection episodes")
    for model, r in result.items():
        if not r["diffs"]:
            print(f"  {model:14s} identical: tables, cells, limit, deployed iterate, choices "
                  f"(pool of {len(r['pool'])})")
            continue
        parts = ", ".join(f"{k} {len(v)}" for k, v in r["diffs"].items())
        own = "none" if not r["own_diffs"] else ", ".join(f"{k} {len(v)}" for k, v in r["own_diffs"].items())
        print(f"  {model:14s} differs: {parts}; in estimates from the model's own logs: {own}  "
              f"(frozen {r['frozen_at']}, pool of {len(r['pool'])})")
        for k, v in r["diffs"].items():
            if k in ("choices", "matched_choices", "limit", "deployed"):
                print(f"      {v[0][:200]}")


def show(benchmark: str, report: Report, examples: int = 3) -> None:
    arms = sorted({a for a, _ in report.counts}, key=lambda a: list(RESEARCH_NAMES.values()).index(a))
    print(f"\n== {benchmark}: {sum(report.episodes.values())} episodes, "
          f"{report.total('stratum')[1]} decisions; run files in their split: {report.split[0]}/{report.split[1]}")
    print(f"{'arm':10s} {'episodes':>8s} " + " ".join(f"{f:>17s}" for f in FIELDS))
    for arm in arms:
        cells = []
        for f in FIELDS:
            m, n = report.counts.get((arm, f), (0, 0))
            cells.append(f"{m}/{n}" if n else "-")
        print(f"{arm:10s} {report.episodes[arm]:8d} " + " ".join(f"{c:>17s}" for c in cells))
    print(f"{'all':10s} {sum(report.episodes.values()):8d} "
          + " ".join(f"{'%d/%d' % report.total(f):>17s}" for f in FIELDS))
    for why, n in sorted(report.skipped.items()):
        print(f"  skipped: {n} x {why}")
    if not report.mismatches:
        print("  no mismatches")
    for (arm, f, want, got), (n, where) in sorted(report.mismatches.items(), key=lambda kv: -kv[1][0])[:50]:
        print(f"  MISMATCH {arm} {f} x{n}: recorded {want} | new {got}   e.g. {where}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark", nargs="+", default=list(data.BENCHMARKS), choices=data.BENCHMARKS)
    ap.add_argument("--phases", nargs="+", default=list(data.PHASES),
                    help="run folders under results/<benchmark>/ (also: test_adaptive, transfer, aa1, aa2)")
    ap.add_argument("--results", default=str(RESULTS))
    ap.add_argument("--per-file", type=int, default=None, help="at most N episodes per run file")
    ap.add_argument("--recorded-plan", action="store_true",
                    help="decide with each run's recorded plan (for runs not planned from the plan cache)")
    ap.add_argument("--refit", action="store_true", help="also refit the frozen artifacts from the collection logs")
    a = ap.parse_args()
    ok = True
    for b in a.benchmark:
        report = replay(b, a.phases, Path(a.results), a.per_file, recorded_plan=a.recorded_plan)
        show(b, report)
        ok &= report.perfect()
        if a.refit:
            show_refit(b, refit(b, Path(a.results)))
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
