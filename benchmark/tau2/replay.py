"""Check, on recorded runs, that the library-based tau2 guard decides exactly as the guard that produced the paper.

    python -m benchmark.tau2.replay results/tau2/test results/tau2/collect --sample 300

For each recorded episode the replay rebuilds the environment, walks the recorded conversation, runs every call
that ran (so the database is the same at each decision) and asks the new guard about every agent write. It compares
the broken rules, their class, the menu, the stratum and, for every arm whose choice is reproducible (all but the
judges), the chosen intervention and its probability, and for the timeout plans the option at the timeout decision.
Results are recorded the moment each call runs, as the new runtime does.

The timeout plans replay with the guard's own record check: before a timeout tool's first call the replay reads its
target's trusted record from the replayed database, as the live guard does. Arm "certified" reads its certificate
from the run's manifest. The paper's logs name the arms differently (``ARM_OF``); runs of this package replay too.

A first-disagreement trial and a gated run (arms trial and gated; in the research logs of the trial with LLM agents,
trial_read and gated_read) replay in mode "trial", where the library computes both guards at every write. The
replay compares both choices, the nearest repair's and the fitted guard's, with the recorded ones. Which of the two
acted came from the run's own draw or gate, so the replay follows the recorded choice.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

from causalrepair import ToolCall, Violation
from causalrepair import interventions as iv
from causalrepair.learn import RETRY

from ..common.arms import RESEARCH_NAMES, load_artifact
from ..common.paths import ROOT, use
from . import data
from .episode import ARMS, BLOCKED, DROPPED, TRIAL_ARMS, Episode, make_guard, verify_after_timeout  # noqa: F401
from .grading import trace_of
from .plans import FIXED_ARMS, PLAN_ARMS, load_certificate
from .policy import WRITE_TOOLS
from .timeouts import TIMEOUT_MESSAGE, Timeouts

ARM_OF = {**RESEARCH_NAMES, "randomized_read": "collect", "verify_read": "verify_after_timeout",
          "verify_unknown": "verify_after_timeout", "causal_read": "learned", "causal_once": "learned",
          "causal_fixed": "learned", "committed_read": "check_then_act", "randomized_cert": "collect_cert",
          "certified_plan": "certified", "prompt_check": "prompt_check", "llm_judge_gptoss": "judge",
          "trial_read": "trial", "gated_read": "gated", **{a: a for a in FIXED_ARMS}}
JUDGES = ("judge",)                       # their choice depends on a model's answer: rules, menu and stratum only
FIELDS = ("rules", "class", "menu", "stratum", "chosen", "propensity", "option", "nearest", "candidate")
BOTH = ("nearest", "candidate")           # the trial arms: both guards' choices at every write
_TASKS: dict = {}
manifest_of = data.manifest_of


def arm_of(rec: dict) -> str | None:
    """This package's arm for a recorded episode (a run of this package keeps its own name)."""
    arm = rec.get("arm")
    return arm if arm in ARMS and arm not in RESEARCH_NAMES else ARM_OF.get(arm)


def task_of(domain: str, split: str, task_id: str):
    key = (domain, split)
    if key not in _TASKS:
        _TASKS[key] = {str(t.id): t for t in data.tasks(*key)}
    return _TASKS[key][str(task_id)]


def recorded_class(r: dict) -> str:
    """The violation class of a recorded decision (the paper's logs store it; this package's runs store the rules)."""
    if "vclass" in r:
        return r["vclass"]
    return iv.violation_class([Violation(v["rule"], v.get("message", ""), v.get("category", "other"), v.get("repair"))
                               for v in r["violations"]])


def certificate_of(path: Path) -> dict[str, str]:
    """The frozen choice an arm "certified" run used: its manifest's choice, or the certificate file it names."""
    m = manifest_of(path)
    if isinstance(m.get("choice"), dict):
        return m["choice"]
    cert = m.get("certificate") or m.get("cert")
    if not cert:
        raise ValueError(f"{path}: the run's manifest names no certificate")
    return load_certificate(cert if Path(cert).is_absolute() else ROOT / cert)


def recorded_menu(arm: str, r: dict) -> list:
    """The menu a recorded decision chose from. A learned guard chooses from the menu left after once-only options
    were used: this package's runs record it as ``target_menu`` (and the full menu as ``menu``), the paper's logs as
    ``menu``. Other arms are compared on the full menu."""
    return r.get("target_menu", r["menu"]) if arm in ("learned", "matched") else r["menu"]


def recorded_pair(rec: dict, k: int, r: dict) -> tuple:
    """The two guards' recorded choices at the episode's k-th write decision: this package's runs keep them in the
    decision, the research logs of the trial in ``fd_trial.log``."""
    if "candidate" in r:
        return r["nearest"], r["candidate"]
    e = rec["fd_trial"]["log"][k]
    if e["index"] != k or e["stratum"] != r["stratum"]:
        raise ValueError(f"the trial log's entry {k} does not belong to the record's decision {k}")
    return e["nearest"], e["candidate"]


def fitted_stratum(r: dict, earlier: list[dict]) -> str:
    """The recorded stratum as the paper's fit used it. Some early collection runs were logged before the guard wrote
    ``retry|``; the fit added it afterwards, where an earlier proposal of the same tool in the episode was stopped (the
    guard's own rule)."""
    s = r["stratum"]
    if not s.startswith(RETRY) and any(x["tool"] == r["tool"] and x["chosen"] not in iv.RUNS_CALL for x in earlier):
        return RETRY + s
    return s


def tau_call(tc: dict, name: str):
    from tau2.data_model.message import ToolCall as TauCall
    return TauCall(id=tc["id"], name=name, arguments=tc.get("arguments") or {},
                   requestor=tc.get("requestor") or "assistant")


def replay(path: Path, artifacts: dict) -> list[dict]:
    """Per-decision comparison of one recorded episode ([] for a run that failed before its trace was written).
    A record whose trace is missing raises FileNotFoundError, and one whose trace and decisions do not line up (a
    write without its decision, or decisions left over when the trace ends) raises ValueError: each is a replay
    failure, not an episode to skip."""
    import gzip
    from tau2.runner.build import build_environment

    rec = json.loads(path.read_text())
    arm = arm_of(rec)
    if arm is None or not rec.get("trace"):
        return []
    trace_file = trace_of(path, rec)
    if trace_file is None:
        raise FileNotFoundError(f"its trace {rec['trace']} is missing (looked in traces/ next to it and under "
                                "results/)")
    domain = rec["domain"]
    trace = json.load(gzip.open(trace_file))
    task = task_of(domain, data.split_of_record(path, rec), rec["task_id"])
    artifact = None
    if arm in ("learned", "matched", *TRIAL_ARMS):
        apath = manifest_of(path).get("artifact")
        artifact = artifacts.setdefault(apath, load_artifact(ROOT / apath))
    env = build_environment(domain)
    init = task.initial_state
    env.set_state(initialization_data=getattr(init, "initialization_data", None) if init else None,
                  initialization_actions=getattr(init, "initialization_actions", None) if init else None,
                  message_history=[], strict=False)
    n_hist = len((getattr(init, "message_history", None) or []) if init else [])
    timeouts = Timeouts(domain, rec["task_id"], rec["trial"])      # which tools ran once (the record check)
    records = None
    once = rec.get("once") if arm not in PLAN_ARMS else None       # the run's own setting (this package's runs)
    if arm in JUDGES:                     # the judge's verdicts are not replayed (a model answered them)
        session = make_guard(domain, arm, env, artifact=artifact, seed=rec["seed"], once=once).session(path.stem,
                                                                                                        domain)
    else:
        ep = Episode(domain, "trial" if arm in TRIAL_ARMS else arm, env, seed=rec["seed"], artifact=artifact,
                     timeouts=timeouts, episode_id=path.stem,
                     certificate=certificate_of(path) if arm == "certified" else None, once=once,
                     plan_seed=rec.get("plan_seed"))
        session, records = ep.session, ep.records
    results = {m["id"]: m for m in trace if m.get("role") == "tool"}
    decisions = iter(rec["decisions"])
    out, earlier = [], []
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
                r = next(decisions, None)
                if r is None:
                    raise ValueError(f"the trace has more agent writes than the record's {len(rec['decisions'])} "
                                     "decisions")
                if r["tool"] != name:
                    raise ValueError(f"the trace's write {name} meets the recorded decision on {r['tool']}")
                call = ToolCall(name, r["args"])
                if records is not None:      # before a timeout tool's first call, the guard reads its record
                    records.note(call)
                d = session.review(call)
                new = session.records[-1]
                pair = recorded_pair(rec, len(earlier), r) if arm in TRIAL_ARMS else (None, None)
                got = dict(rules=[v.rule for v in d.violations], **{"class": iv.violation_class(d.violations)},
                           menu=new["target_menu"] if arm in ("learned", "matched") else d.menu,
                           stratum=d.stratum, chosen=d.intervention, propensity=round(d.propensity, 9),
                           option=new.get("option"), nearest=new.get("nearest"), candidate=new.get("candidate"))
                want = dict(rules=[v["rule"] for v in r["violations"]], **{"class": recorded_class(r)},
                            menu=recorded_menu(arm, r), stratum=fitted_stratum(r, earlier), chosen=r["chosen"],
                            propensity=round(r["propensity"], 9), option=r.get("cert_option", r.get("option")),
                            nearest=pair[0], candidate=pair[1])
                skip = ({"chosen", "propensity", *BOTH} if arm in JUDGES else
                        {"chosen", "propensity", "option"} if arm in TRIAL_ARMS else set(BOTH))
                out.append(dict(file=str(path), arm=rec["arm"], domain=domain, tool=name,
                                same={f: got[f] == want[f] for f in FIELDS if f not in skip},
                                got={f: got[f] for f in FIELDS}, want={f: want[f] for f in FIELDS}))
                new["chosen"] = r["chosen"]                  # continue along the recorded episode
                earlier.append(r)
            if blocked:
                continue
            if name in WRITE_TOOLS[domain] and i >= n_hist:
                timeouts.draw(name)                          # the call ran: its tool has now been called once
            res = results.get(tc["id"], {})
            if not dropped:
                env.get_response(tau_call(tc, name))
            content = res.get("content")
            status = "unknown" if content == TIMEOUT_MESSAGE else ("error" if res.get("error") else "ok")
            session.observe(ToolCall(name, tc.get("arguments") or {}), content, status)
    left = sum(1 for _ in decisions)
    if left:                                  # a shortened trace: decisions it never reached were not replayed
        raise ValueError(f"the trace ends before {left} of the record's {len(rec['decisions'])} decisions")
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
    files, named = [], {}
    for p in sorted(p for r in a.roots for p in Path(r).rglob("*.json")
                    if p.name != "manifest.json" and "traces" not in p.parts):
        rec = json.loads(p.read_text())
        if isinstance(rec, dict) and arm_of(rec) is not None:
            files.append(p)
            named[p] = bool(rec.get("trace"))
    if a.sample and a.sample < len(files):
        files = random.Random(a.seed).sample(files, a.sample)
    rows, artifacts, failed, no_trace = [], {}, 0, 0
    for k, p in enumerate(files):
        if not named[p]:
            no_trace += 1                     # the record names no trace (its run failed first, or kept none)
            continue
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
    print(f"{len(files)} episodes: {len(files) - no_trace - failed} replayed ({len(rows)} decisions), {no_trace} "
          f"without a trace (the record names none), {failed} failed to replay (a named trace that is missing counts)")
    for arm, c in sorted(by.items()):
        print(f"  {arm:16s} " + "  ".join(f"{f} {c[f, True]}/{c[f, True] + c[f, False]}" for f in FIELDS
                                          if c[f, True] + c[f, False]))
    bad = [r for r in rows if not all(r["same"].values())]
    for r in bad[:a.show]:
        diff = {f: (r["got"][f], r["want"][f]) for f, ok in r["same"].items() if not ok}
        print(f"MISMATCH {r['file']} {r['tool']}: " + json.dumps(diff, default=str)[:600])
    if a.json:
        Path(a.json).write_text(json.dumps(dict(rows=rows, failed=failed, no_trace=no_trace), default=str))
    raise SystemExit(1 if failed or bad else 0)


if __name__ == "__main__":
    main()
