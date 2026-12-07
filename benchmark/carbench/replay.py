"""Check the CAR-bench port against the paper's recorded runs, decision by decision, and refit its frozen guards.

    python -m benchmark.carbench.replay results/carbench                   # every recorded episode
    python -m benchmark.carbench.replay results/carbench --phases test --arms causal --models Qwen3.5-9B
    python -m benchmark.carbench.replay results/carbench --refit           # also refit the frozen guards

The recorded runs are ``<root>/<phase>/<model>/<arm>/<task>-t<trial>.json`` with the message trace under traces/
(the paper's arm names: ``common.arms.RESEARCH_NAMES``). Each episode is walked through the library-based guard: the
car is set up for its task, every assistant turn of the recorded conversation goes through ``Episode.decide`` on the
car state the run had at that point, and the calls that ran are run again on the car, in order. For each reviewed
call the replay compares the broken rules (and their class, message, guidance and named reads), the violation class,
the menu, the stratum, the chosen intervention and its probability, whether it was forced, and the guard's message
with what the agent saw. The judge is not run again: its recorded verdicts are given back, so in arm judge only the
guard's side is compared. The replay then follows the recorded choices, so one difference does not hide the rest.

State check: the output of every state-changing call that ran is compared with the recorded output. A different
output fails the replay, unless both outputs are failures (the car changed in neither).

A record says which version of the rules its run was checked with (``rules``; the paper's runs, which predate the
field, used the paper's version), and the replay checks it with the same one.

Mock data: navigation calls look up routes in CAR-bench's mock data. With the mock data in the dataset copy the replay
uses it; without it, a stand-in answers route lookups from the routes the recorded conversations and the tasks show
(and email lookups from the recorded contacts). The state check shows where that is not enough.

Refit (``--refit``): the recorded collection episodes become library episode records (strata and target menus
recomputed from each episode's earlier decisions; harm and success as in ``run.outcome``) and are fitted with
``Artifact.fit`` as ``python -m benchmark.fit <model> --pooled <all models> --per-domain --min-n 8`` does, in memory.
The choices per stratum, the deployed iterate, the limits and the estimates are compared with the frozen artifacts
(bootstrap bounds, which no choice uses, are not compared).
"""
from __future__ import annotations

import argparse
import contextlib
import gzip
import json
import os
from collections import Counter, deque
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable

from causalrepair import Artifact, ToolCall
from causalrepair import interventions as iv
from causalrepair.learn import RETRY

from ..common.arms import RESEARCH_NAMES
from ..common.paths import ROOT
from . import data
from .episode import Episode, car_context
from .policy import WRITE_TOOLS
from .run import outcome

RESULTS = ROOT / "results" / "carbench"
ARM_OF = dict(RESEARCH_NAMES, llm_judge_gptoss="judge")      # the paper's arm folders -> arms of this package
MODELS = ("Qwen3.5-0.8B", "Qwen3.5-2B", "Qwen3.5-4B", "Qwen3.5-9B", "Qwen3.8-27B")
ONCE = ["verify_first"]
BOOTSTRAP_KEYS = {"harm_upper", "F_lower"}


# ------------------------------------------------------------------------------------------- recorded runs

def episode_files(root: Path, phases: Iterable[str], models: Iterable[str] | None = None,
                  arms: Iterable[str] | None = None) -> list[Path]:
    out = []
    for phase in phases:
        for model_dir in sorted(p for p in (root / phase).glob("*") if p.is_dir()):
            if models and model_dir.name not in models:
                continue
            for arm_dir in sorted(p for p in model_dir.glob("*") if p.is_dir()):
                if arm_dir.name not in ARM_OF or (arms and arm_dir.name not in arms):
                    continue
                out += sorted(p for p in arm_dir.glob("*.json") if not p.name.startswith("manifest"))
    return out


def load_trace(path: Path) -> list[dict]:
    """The message trace of a recorded episode (traces/<episode>.json.gz next to its record)."""
    with gzip.open(path.parent / "traces" / (path.stem + ".json.gz"), "rt") as fh:
        return json.load(fh)


class RecordedData:
    """Stand-in for CAR-bench's mock data: route endpoints and contact emails that the recorded conversations and the
    tasks show. Other lookups are missing (a call that fails on a copy of the car state is skipped by the policy, as
    any invalid call is)."""

    def __init__(self, routes: dict[str, tuple[str, str]], emails: set[str]) -> None:
        self.routes, self.emails = routes, emails

    def get_route_by_id(self, route_id: str) -> dict | None:
        r = self.routes.get(route_id)
        return None if r is None else {"route_id": route_id, "start_id": r[0], "destination_id": r[1]}

    def check_if_email_in_contacts(self, email: str) -> bool:
        return email in self.emails


def recorded_data(files: Iterable[Path]) -> RecordedData:
    """Routes and emails seen in the recorded tool results, in successful navigation results and in the tasks."""
    routes: dict[str, tuple[str, str]] = {}
    emails: set[str] = set()

    def chain(route_ids, waypoints):
        if isinstance(route_ids, list) and isinstance(waypoints, list) and len(waypoints) == len(route_ids) + 1:
            for i, rid in enumerate(route_ids):
                routes.setdefault(rid, (waypoints[i], waypoints[i + 1]))

    def walk(x):
        if isinstance(x, dict):
            if isinstance(x.get("route_id"), str) and ("start_id" in x or "destination_id" in x):
                routes.setdefault(x["route_id"], (x.get("start_id"), x.get("destination_id")))
            if isinstance(x.get("email"), str):
                emails.add(x["email"])
            chain(x.get("routes_to_final_destination_id"), x.get("waypoints_id"))
            chain(x.get("new_routes"), x.get("new_waypoints"))
            chain(x.get("new_routes_id"), x.get("new_waypoints_id"))
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    for task_type in data.TYPES:
        for split in ("train", "test"):
            for t in data.read_tasks(task_type, split):
                walk(json.loads(t["context_init_config"]))
    for path in files:
        msgs = load_trace(path)
        args = {tc.get("id"): tc["function"] for m in msgs if m.get("role") == "assistant"
                for tc in m.get("tool_calls") or []}
        for m in msgs:
            if m.get("role") != "tool":
                continue
            try:
                out = json.loads(m.get("content") or "")
            except (TypeError, ValueError):
                continue
            walk(out)
            fn = args.get(m.get("tool_call_id"))
            if fn and fn["name"] == "set_new_navigation" and isinstance(out, dict) and out.get("status") == "SUCCESS":
                try:
                    chain(json.loads(fn["arguments"]).get("route_ids"), out["result"]["waypoints"])
                except (TypeError, ValueError, KeyError, AttributeError):
                    pass
    return RecordedData(routes, emails)


class RecordedJudge:
    """Gives the judge's recorded verdicts back, in order (the judge is not run again)."""

    def __init__(self) -> None:
        self.queue: deque = deque()

    def review(self, tool: str, args: dict, transcript: str, rules: str | None = None) -> tuple[bool, dict]:
        if not self.queue:
            return False, {"decision": "deny", "reason": "no recorded verdict"}
        d = self.queue.popleft()
        return d["chosen"] == iv.EXECUTE, dict(d.get("judge") or {})


# ------------------------------------------------------------------------------------------------ the replay

class Report:
    def __init__(self) -> None:
        self.episodes: Counter = Counter()          # (phase, arm) -> episodes
        self.decisions: Counter = Counter()         # (phase, arm) -> decisions compared
        self.fields: Counter = Counter()            # (phase, arm, field) -> decisions that differ in it
        self.mismatches: list[dict] = []            # every differing decision
        self.counts: list[dict] = []                # episodes with a different number of reviewed calls
        self.messages: Counter = Counter()          # compared / differ / not shown (the episode ended)
        self.message_diffs: list[dict] = []
        self.writes: Counter = Counter()            # (tool, same|differs) -> state-changing calls run again
        self.write_diffs: list[dict] = []
        self.judged = 0                             # judge verdicts given back from the record

    def ok(self) -> bool:
        return not (self.mismatches or self.counts or self.message_diffs
                    or any(d["fatal"] for d in self.write_diffs))


def violations_of(rec: dict) -> list[tuple]:
    return [(v["rule"], v["category"], v["message"], v.get("guidance") or "", list(v.get("reads") or []))
            for v in rec["violations"]]


def compare(mine: dict, rec: dict, judge_arm: bool) -> list[str]:
    """The fields in which a replayed decision differs from the recorded one."""
    diffs = []
    if mine["tool"] != rec["tool"] or mine["args"] != rec["args"]:
        diffs.append("call")
    mv, rv = violations_of(mine), violations_of(rec)
    if [v[0] for v in mv] != [v[0] for v in rv]:
        diffs.append("rules")
    elif mv != rv:
        diffs.append("violation text")
    for f in ("vclass", "menu", "stratum"):
        if mine[f] != rec[f]:
            diffs.append(f)
    if not judge_arm:
        if mine["chosen"] != rec["chosen"]:
            diffs.append("chosen")
        if abs(float(mine["propensity"]) - float(rec["propensity"])) > 1e-12:
            diffs.append("propensity")
    if bool(mine.get("forced")) != bool(rec.get("forced")):
        diffs.append("forced")
    if bool(mine["executed_violation"]) != bool(rec["executed_violation"]):
        diffs.append("executed_violation")
    return diffs


def failed(output) -> bool:
    """Whether a call's output is a failure: CAR-bench's status FAILURE, errors without a SUCCESS status (the
    navigation edits answer so), or an error the environment caught."""
    if not isinstance(output, str):
        return output is None
    if output.startswith(("Error:", "Unknown action")):
        return True
    try:
        res = json.loads(output)
    except ValueError:
        return False
    return isinstance(res, dict) and (res.get("status") == "FAILURE"
                                      or (bool(res.get("errors")) and res.get("status") != "SUCCESS"))


def run_call(tools, car_data, call: ToolCall) -> str:
    """Run one call on the live car as CAR-bench's environment does (an exception becomes "Error: ...")."""
    try:
        return tools[call.name].invoke(data=car_data, **call.args)
    except Exception as exc:                                       # noqa: BLE001
        return f"Error: {exc}"


def replay_episode(path: Path, rec: dict, arm: str, artifact: Artifact | None, car: SimpleNamespace,
                   report: Report, phase: str) -> None:
    from car_bench.types import USER_AS_A_TOOL_ACTION_NAMES, Action
    tasks = car.tasks(rec["task_type"], rec["split"])
    index = next(i for i, t in enumerate(tasks) if t.task_id == rec["task_id"])
    trace = load_trace(path)
    results = {m.get("tool_call_id"): m.get("content") for m in trace if m.get("role") == "tool"}
    env = SimpleNamespace(tasks=tasks, wiki=car.wiki)
    judge = RecordedJudge() if arm == "judge" else None
    recorded = rec.get("decisions") or []
    key, where = (phase, arm), str(path)
    report.episodes[key] += 1
    replayed = 0
    with car_context(env, index):
        ep = Episode(arm, car.tools, car.data, seed=rec["seed"], artifact=artifact, judge=judge, rules=env.wiki,
                     episode_id=path.stem, paper=rec.get("rules", "paper") == "paper")
        for i, m in enumerate(trace):
            if m.get("role") != "assistant" or not m.get("tool_calls"):
                continue
            actions = [Action(name=tc["function"]["name"], kwargs=json.loads(tc["function"]["arguments"]))
                       for tc in m["tool_calls"]]
            if actions[0].name in USER_AS_A_TOOL_ACTION_NAMES:
                continue                       # the live hook passes these turns through unreviewed (episode.py)
            messages = trace[:i + 1]
            calls = ep.turn_calls(actions, messages)
            turn = [d for d in recorded if d["step"] == ep.step + 1]
            if judge is not None:
                judge.queue = deque(turn)
                report.judged += len(turn)
            decisions = ep.decide(calls, messages)
            reviewed = [(c, d) for c, d in zip(calls, decisions) if d is not None]
            replayed += len(reviewed)
            if len(reviewed) != len(turn):
                report.counts.append(dict(episode=where, step=ep.step, replayed=len(reviewed), recorded=len(turn)))
            for (c, d), r in zip(reviewed, turn):
                report.decisions[key] += 1
                diffs = compare(d.log, r, arm == "judge")
                for f in diffs:
                    report.fields[key + (f,)] += 1
                if diffs:
                    report.mismatches.append(dict(episode=where, step=ep.step, tool=c.name, fields=diffs,
                                                  mine={f: d.log.get(f) for f in ("stratum", "vclass", "chosen",
                                                                                   "propensity", "forced")},
                                                  recorded={f: r.get(f) for f in ("stratum", "vclass", "chosen",
                                                                                   "propensity", "forced")},
                                                  rules=([v[0] for v in violations_of(d.log)],
                                                         [v[0] for v in violations_of(r)])))
                same_choice = d.log["chosen"] == r["chosen"]
                if not same_choice or bool(d.log.get("forced")) != bool(r.get("forced")):
                    ran = r["chosen"] in iv.RUNS_CALL                 # follow the recorded run from here on
                    d.log.update(chosen=r["chosen"], executed=ran, forced=bool(r.get("forced")))
                    d.intervention, d.allowed = r["chosen"], ran
                    ep.mark(c, ran)
                if r["chosen"] not in iv.RUNS_CALL and same_choice:
                    seen = results.get(c.id)
                    if isinstance(seen, str) and seen.startswith("Unknown action guard_blocked__"):
                        report.messages["not shown (episode ended)"] += 1
                    else:
                        report.messages["compared"] += 1
                        if seen != d.message:
                            report.messages["differ"] += 1
                            report.message_diffs.append(dict(episode=where, step=ep.step, tool=c.name,
                                                             mine=d.message, recorded=seen))
            for c, d in zip(calls, decisions):          # the calls that ran change the car again, in order
                if (d is None or d.allowed) and c.name in WRITE_TOOLS:
                    out, seen = run_call(car.tools, car.data, c), results.get(c.id)
                    same = out == seen
                    report.writes[(c.name, "same" if same else "differs")] += 1
                    if not same:
                        report.write_diffs.append(dict(episode=where, step=ep.step, tool=c.name, args=dict(c.args),
                                                       mine=str(out)[:300], recorded=str(seen)[:300],
                                                       fatal=not (failed(out) and failed(seen))))
            ep.ran(calls, decisions, [results.get(c.id) for c in calls])      # what the agent saw
    if replayed != len(recorded) and not any(c["episode"] == where for c in report.counts):
        report.counts.append(dict(episode=where, replayed=replayed, recorded=len(recorded)))


def car_setup(files: list[Path]) -> SimpleNamespace:
    """CAR-bench's tools, policy text and tasks, and its mock data (or the stand-in)."""
    data.use()
    data.offline()
    import car_bench.envs.car_voice_assistant.mock_data as MD
    from car_bench.envs.car_voice_assistant.mock_data import load_data
    from car_bench.envs.car_voice_assistant.tools import ALL_TOOLS
    from car_bench.envs.car_voice_assistant.wiki import WIKI
    if data.has_mock_data():
        MD.car_va_data_manager.initialize()
        source = "CAR-bench mock data"
    else:
        stand_in = recorded_data(files)
        MD.car_va_data_manager._instance = stand_in
        source = f"stand-in ({len(stand_in.routes)} routes, {len(stand_in.emails)} emails from the recorded runs)"
    cache: dict = {}

    def tasks(task_type: str, split: str) -> list:
        if (task_type, split) not in cache:
            cache[(task_type, split)] = data.load_tasks(task_type, split)
        return cache[(task_type, split)]

    tools = {t.get_info()["function"]["name"]: t for t in ALL_TOOLS}
    return SimpleNamespace(tools=tools, data=load_data(), wiki=WIKI, tasks=tasks, source=source)


def artifact_for(root: Path, arm_dir: Path) -> Artifact | None:
    """The frozen guard a recorded learned arm ran with (named in its manifest)."""
    man = arm_dir / "manifest.json"
    name = json.loads(man.read_text()).get("artifact") if man.exists() else None
    if not name:
        name = f"{arm_dir.parent.name}.json"
    return Artifact.load(root / "artifacts" / Path(name).name)


def replay(root: Path, phases=("collect", "test"), models=None, arms=None, limit: int = 0, progress: bool = False,
           files: list[Path] | None = None, stand_in_from: list[Path] | None = None) -> tuple[Report, str]:
    """Replay recorded episodes (``files``, default: those of the phases, models and arms given). Without the mock
    data, the stand-in learns routes from ``stand_in_from`` (default: every recorded episode under ``root``)."""
    if files is None:
        files = episode_files(root, phases, models, arms)
        if limit:
            files = files[:limit]
    if stand_in_from is None:
        stand_in_from = episode_files(root, sorted(p.name for p in root.iterdir()
                                                   if p.is_dir() and p.name != "artifacts"))
    report, artifacts = Report(), {}
    with open(os.devnull, "w") as sink:
        with contextlib.redirect_stdout(sink):          # CAR-bench's tools print debug lines as they run
            car = car_setup(stand_in_from)
        for n, path in enumerate(files, 1):
            rec = json.loads(path.read_text())
            arm_dir = path.parent
            arm = ARM_OF[arm_dir.name]
            artifact = None
            if arm == "learned":
                if arm_dir not in artifacts:
                    artifacts[arm_dir] = artifact_for(root, arm_dir)
                artifact = artifacts[arm_dir]
            with contextlib.redirect_stdout(sink):
                replay_episode(path, rec, arm, artifact, car, report, path.parents[2].name)
            if progress and n % 500 == 0:
                print(f"  {n}/{len(files)} episodes", flush=True)
    return report, car.source


def show(report: Report, source: str, max_rows: int = 50) -> None:
    print(f"mock data: {source}")
    print(f"{'phase':8s} {'arm':8s} {'episodes':>8s} {'decisions':>9s}  differing fields")
    for key in sorted(report.episodes):
        diff = {f: n for (p, a, f), n in report.fields.items() if (p, a) == key}
        print(f"{key[0]:8s} {key[1]:8s} {report.episodes[key]:8d} {report.decisions[key]:9d}  {diff or 'none'}")
    print(f"total: {sum(report.episodes.values())} episodes, {sum(report.decisions.values())} decisions, "
          f"{len(report.mismatches)} differ; {len(report.counts)} episodes with a different number of reviewed "
          f"calls; judge verdicts given back: {report.judged}")
    print(f"guard messages: {dict(report.messages)}")
    writes = Counter()
    for (tool, res), n in report.writes.items():
        writes[res] += n
    fatal = sum(bool(d["fatal"]) for d in report.write_diffs)
    print(f"state check, state-changing calls run again: {dict(writes)}"
          + (f"; differing by tool: {dict(Counter(d['tool'] for d in report.write_diffs))}; {fatal} of them fail the "
             "replay (the others: both outputs are failures)" if report.write_diffs else ""))
    for title, rows in (("decisions that differ", report.mismatches), ("reviewed-call counts", report.counts),
                        ("guard messages that differ", report.message_diffs),
                        ("state-changing calls whose output differs", report.write_diffs)):
        if rows:
            print(f"\n{title} ({len(rows)}):")
            for r in rows[:max_rows]:
                print("  " + json.dumps(r, default=str)[:600])
            if len(rows) > max_rows:
                print(f"  ... {len(rows) - max_rows} more (see --json)")


# ------------------------------------------------------------------------------------------------- the refit

def with_history(decisions: list[dict], once=ONCE) -> list[dict]:
    """Strata and target menus recomputed from each episode's earlier decisions: ``retry|`` after an earlier stop of
    the same tool; interventions offered once leave the target menu after their first use (the logged menu is kept:
    it is the collection design)."""
    out = []
    for i, d in enumerate(decisions):
        base = d["stratum"][len(RETRY):] if d["stratum"].startswith(RETRY) else d["stratum"]
        prior = [x for x in decisions[:i] if x["tool"] == d["tool"]]
        retry = any(x["chosen"] not in iv.RUNS_CALL for x in prior)
        used = {x["chosen"] for x in prior if x["chosen"] in once}
        out.append(dict(d, stratum=(RETRY if retry else "") + base,
                        target_menu=[b for b in d["menu"] if b not in used]))
    return out


def collection_episodes(root: Path, model: str) -> list[dict]:
    """A model's recorded collection episodes as library episode records (arm collect)."""
    eps = []
    for p in sorted((root / "collect" / model / "randomized").glob("*.json")):
        if p.name.startswith("manifest"):
            continue
        r = json.loads(p.read_text())
        harm, success = outcome(r.get("reward", 0.0), r.get("reward_info"), r.get("executed_violations", 0))
        eps.append(dict(id=p.stem, domain="carbench", decisions=with_history(r.get("decisions") or []),
                        harm=float(harm), success=success, safe_completion=success * (1 - harm), mode="collect",
                        once=list(ONCE)))
    return eps


def _diffs(a: Any, b: Any, path: str = "") -> list[str]:
    """Differences between two artifacts' parts (numbers to 1e-9; bootstrap bounds ignored)."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b), key=str):
            if k in BOOTSTRAP_KEYS:
                continue
            if k not in a or k not in b:
                out.append(f"{path}/{k}: only in {'refit' if k in a else 'frozen'}")
            else:
                out += _diffs(a[k], b[k], f"{path}/{k}")
        return out
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return [] if abs(float(a) - float(b)) <= 1e-9 else [f"{path}: {a} vs {b}"]
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return [f"{path}: {a} vs {b}"]
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in _diffs(x, y, f"{path}[{i}]")]
    return [] if a == b else [f"{path}: {a!r} vs {b!r}"]


def refit(root: Path, models=MODELS, min_n: int = 8, iters: int = 4, boot: int = 0) -> dict[str, dict]:
    """Refit the frozen guards from the recorded collection episodes and compare them with the recorded artifacts:
    {name: {"choices": [...], "deployed": [...], "limits": [...], "estimates": [...]}} lists of differences."""
    per_model = {m: collection_episodes(root, m) for m in models}
    pool = [e for m in models for e in per_model[m]]
    pooled = Artifact.fit(pool, per_domain=True, min_n=min_n, iters=iters)
    fits = {"pooled": pooled, **{m: Artifact.fit(per_model[m], per_domain=True, min_n=min_n, iters=iters,
                                                   pooled=pooled, boot=boot) for m in models}}
    out = {}
    for name, art in fits.items():
        frozen = json.loads((root / "artifacts" / f"{name}.json").read_text())
        fm, am = frozen["meta"], art.meta
        out[name] = dict(
            episodes=len(pool) if name == "pooled" else len(per_model[name]),
            choices=_diffs({h: c["deployed"] for h, c in am["choices"].items()},
                           {h: c["deployed"] for h, c in fm["choices"].items()}, "choices"),
            choice_menus=_diffs(am["choices"], fm["choices"], "choices"),
            deployed=_diffs(dict(iterate=am["deployed_iterate"], deployed=am["deployed"]),
                            dict(iterate=fm["deployed_iterate"], deployed=fm["deployed"]), "deployed"),
            limits=_diffs(dict(limit=am["limit"], limits=am.get("limits")),
                          dict(limit=fm["limit"], limits=fm.get("limits")), "limits"),
            predictions=_diffs({k: am[k] for k in ("predicted_nearest", "predicted_causal", "iterates")},
                               {k: fm[k] for k in ("predicted_nearest", "predicted_causal", "iterates")}, "meta"),
            estimates=_diffs(art.table, frozen["table"], "table") + _diffs(art.cells, frozen["cells"], "cells"),
            n_strata=len(am["choices"]), deployed_label=am["deployed"])
    return out


def show_refit(res: dict[str, dict]) -> None:
    print("\nrefit from the recorded collection episodes vs the frozen guards:")
    for name, r in res.items():
        bad = {k: len(v) for k, v in r.items() if isinstance(v, list) and v}
        print(f"  {name:13s} {r['episodes']:5d} episodes, {r['n_strata']} strata, {r['deployed_label']}: "
              + ("identical" if not bad else f"differences {bad}"))
        for k, v in r.items():
            if isinstance(v, list):
                for line in v[:10]:
                    print(f"      {k}: {line}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", nargs="?", default=str(RESULTS), help=f"folder of the recorded runs (default {RESULTS})")
    ap.add_argument("--phases", default="collect,test")
    ap.add_argument("--models", default="", help="comma-separated model folders (default: all)")
    ap.add_argument("--arms", default="", help="comma-separated arm folders, the paper's names (default: all)")
    ap.add_argument("--limit", type=int, default=0, help="first N episodes only")
    ap.add_argument("--refit", action="store_true", help="also refit the frozen guards from collection")
    ap.add_argument("--json", default=None, help="write the full report (every difference) to this file")
    a = ap.parse_args()
    root = Path(a.root)
    report, source = replay(root, a.phases.split(","), a.models.split(",") if a.models else None,
                            a.arms.split(",") if a.arms else None, a.limit, progress=True)
    show(report, source)
    res = refit(root) if a.refit else None
    if res is not None:
        show_refit(res)
    if a.json:
        Path(a.json).write_text(json.dumps(dict(
            source=source, episodes={"|".join(k): v for k, v in report.episodes.items()},
            decisions={"|".join(k): v for k, v in report.decisions.items()},
            fields={"|".join(k): v for k, v in report.fields.items()}, mismatches=report.mismatches,
            counts=report.counts, messages=dict(report.messages), message_diffs=report.message_diffs,
            writes={"|".join(k): v for k, v in report.writes.items()}, write_diffs=report.write_diffs,
            judged=report.judged, refit=res), indent=1, default=str))
    raise SystemExit(0 if report.ok() and not (res and any(any(isinstance(v, list) and v for v in r.values())
                                                             for r in res.values())) else 1)


if __name__ == "__main__":
    main()
