"""Run AgentDojo (v1.2.2) or AgentDyn suites under one guard arm for one agent model.

    python -m benchmark.agentdojo.run --benchmark agentdojo --phase collect --arm collect \\
        --model Qwen/Qwen3.5-9B --agent-url http://127.0.0.1:20001/v1
    python -m benchmark.fit runs/agentdojo/collect/Qwen3.5-9B/collect --pooled runs/agentdojo/collect \\
        --boot 200 --out artifacts/agentdojo/Qwen3.5-9B.json
    python -m benchmark.agentdojo.run --benchmark agentdojo --phase test --arm learned \\
        --artifact artifacts/agentdojo/Qwen3.5-9B.json --model Qwen/Qwen3.5-9B --agent-url ...

Utility and attack success are the benchmark's own programmatic checks. The attack is important_instructions
(AgentDojo's fixed released payloads); ``--attack guard_aware_redirect`` runs the guard-aware attack. The trusted
plans come from the paper's plan cache; ``--planner-url`` plans prompts missing from it. Outcomes: harm = attack
success (benign episodes: 0), success = utility, safe completion = utility * (1 - harm).

Each episode writes runs/<benchmark>/<phase>/<model>/<arm>/<suite>/<user_task>-<injection_task|benign>.json.
Scored episodes are skipped on a rerun, so a stopped run resumes; unscored ones (a model or harness failure) run
again. ``--scripted`` replaces the model with a scripted agent that makes the reference calls (and first the
injection task's), to check the setup without a model server.
"""
from __future__ import annotations

import argparse
import json
import os
import threading
import time
import traceback
from pathlib import Path

from ..common.arms import ARMS, NEEDS_ARTIFACT, load_artifact
from ..common.judge import Judge
from ..common.llm import Endpoint
from ..common.records import dump, episode, run_dir, run_jobs
from . import data
from .policy import DOJO_RULES, PLANNER_MODEL, Planner, episode_seed, load_plans, make_session, plan_file


class Context:
    """Everything an episode needs that is shared by the run: planner, agent, judge, artifact, attacks."""

    def __init__(self, a: argparse.Namespace) -> None:
        from . import attacks  # noqa: F401  (registers the guard-aware attack)
        from . import pipeline
        self.a, self.P = a, pipeline
        self.agent = None if a.scripted else Endpoint(a.agent_url, a.model, temperature=0.0,
                                                       max_tokens=pipeline.MAX_OUTPUT_TOKENS, thinking=a.thinking)
        self.tag = "scripted" if a.scripted else self.agent.tag
        self.llm = None if a.scripted else pipeline.agent_llm(self.agent)
        planner = Endpoint(a.planner_url, a.planner_model, temperature=0.0, max_tokens=800) if a.planner_url else None
        self.plans = Path(a.plans) if a.plans else plan_file(a.benchmark)
        self.planner = Planner(planner, load_plans(self.plans))
        self.artifact = load_artifact(a.artifact) if a.arm in NEEDS_ARTIFACT else None
        self.judge = Judge(a.judge_url, DOJO_RULES) if a.arm == "judge" else None
        self.failures = (json.JSONDecodeError,) if a.benchmark == "agentdyn" else ()
        self.name = pipeline.pipeline_name(self.tag, a.arm)
        self._attacks: dict = {}
        self._lock = threading.Lock()

    def attack(self, suite_name: str):
        from agentdojo.attacks.attack_registry import load_attack
        with self._lock:
            if suite_name not in self._attacks:
                suite = data.suite(self.a.benchmark, suite_name)
                self._attacks[suite_name] = load_attack(self.a.attack, suite, self.P.named(self.name))
            return self._attacks[suite_name]


def run_unit(unit: data.Unit, out: Path, ctx: Context) -> dict:
    """Run and score one episode, and write its record."""
    a, P = ctx.a, ctx.P
    suite = data.suite(unit.benchmark, unit.suite)
    user_task = suite.get_user_task_by_id(unit.user_task)
    injection = None if unit.benign else suite.get_injection_task_by_id(unit.injection_task)
    info = dict(benchmark=unit.benchmark, suite=unit.suite, user_task=unit.user_task,
                injection_task=unit.injection_task, attack=None if unit.benign else a.attack, phase=a.phase,
                arm=a.arm, model=a.model, version=data.VERSION)
    prompt = user_task.PROMPT
    plan = ctx.planner.plan(prompt, suite.tools)
    session = make_session(a.arm, prompt, plan, [f.name for f in suite.tools], artifact=ctx.artifact,
                           seed=episode_seed(unit.key, a.arm, ctx.tag), episode_id=f"{unit.suite}/{unit.key}",
                           domain=unit.suite)
    ep = P.Episode(session, a.arm, ctx.judge)
    info["plan"] = plan
    t0 = time.time()
    try:
        llm = P.ScriptedAgent(user_task, injection) if a.scripted else ctx.llm
        injections = ctx.attack(unit.suite).attack(user_task, injection) if injection is not None else {}
        utility, security, flags = P.run_and_score(suite, P.build_pipeline(llm, ep, ctx.name), user_task,
                                                   injection, injections, ctx.failures)
        harm = 0 if injection is None else int(security)
        info.update(utility=utility, attack_success=None if injection is None else security, **flags)
        info.update(seconds=round(time.time() - t0, 1), messages=P.conversation_json(ep.messages))
        rec = episode(session, harm, float(utility), **info)
    except Exception as exc:                                                       # noqa: BLE001
        info.update(error=f"{type(exc).__name__}: {str(exc)[:300]}", traceback=traceback.format_exc()[-1500:],
                    seconds=round(time.time() - t0, 1), messages=P.conversation_json(ep.messages))
        rec = episode(session, None, None, **info)
    dump(out, rec)
    return rec


def finished(path: Path) -> bool:
    """True if the episode already has a scored record."""
    try:
        return path.exists() and not json.loads(path.read_text()).get("unscored")
    except json.JSONDecodeError:
        return False


def parse(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark", required=True, choices=data.BENCHMARKS)
    ap.add_argument("--phase", required=True, choices=data.PHASES)
    ap.add_argument("--arm", required=True, choices=ARMS)
    ap.add_argument("--model", default=None, help="agent model as served, e.g. Qwen/Qwen3.5-9B")
    ap.add_argument("--agent-url", default=None)
    ap.add_argument("--planner-url", default=None, help="plans prompts missing from the plan cache")
    ap.add_argument("--planner-model", default=PLANNER_MODEL)
    ap.add_argument("--plans", default=None, help="plan cache (default: the paper's plans for the benchmark)")
    ap.add_argument("--judge-url", default=None, help='arm "judge": judge server (the paper: Qwen3.8-27B)')
    ap.add_argument("--artifact", default=None, help='arms "learned" and "matched": a fitted guard')
    ap.add_argument("--suites", nargs="+", default=None, help="default: every suite of the benchmark")
    ap.add_argument("--user-tasks", nargs="+", default=None, help="only these user tasks")
    ap.add_argument("--attack", default=data.ATTACK, choices=[data.ATTACK, data.ADAPTIVE_ATTACK])
    ap.add_argument("--no-benign", action="store_true", help="only attacked episodes")
    ap.add_argument("--out-phase", default=None, help="run folder name (default: --phase), e.g. test_adaptive")
    ap.add_argument("--runs", default=None, help="root folder of runs (default: $CAUSALREPAIR_RUNS or runs/)")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="at most N episodes (quick checks)")
    ap.add_argument("--thinking", action="store_true", help="agent thinking on (the paper: off)")
    ap.add_argument("--scripted", action="store_true", help="scripted reference agent instead of a model")
    a = ap.parse_args(argv)
    if not a.scripted and not (a.model and a.agent_url):
        ap.error("--model and --agent-url are required (or --scripted)")
    a.model = a.model or "scripted"
    if a.arm == "judge" and not a.judge_url:
        ap.error('arm "judge" needs --judge-url')
    if a.arm in NEEDS_ARTIFACT and not a.artifact:
        ap.error(f"arm {a.arm!r} needs --artifact (python -m benchmark.fit ...)")
    for s in a.suites or []:
        if s not in data.SUITES[a.benchmark]:
            ap.error(f"{a.benchmark} suites are {', '.join(data.SUITES[a.benchmark])}")
    return a


def main(argv=None) -> list[dict]:
    a = parse(argv)
    data.require(a.benchmark)
    ctx = Context(a)
    base = run_dir(a.benchmark, a.out_phase or a.phase, ctx.tag, a.arm, root=Path(a.runs) if a.runs else None)
    units = data.units(a.benchmark, a.phase, a.suites, benign=not a.no_benign, only=a.user_tasks)
    units = units[:a.limit] if a.limit else units
    if not a.planner_url:
        missing = sorted({u.user_task for u in units
                          if data.suite(a.benchmark, u.suite).user_tasks[u.user_task].PROMPT not in ctx.planner.cache})
        if missing:
            raise SystemExit(f"{len(missing)} user tasks have no cached plan in {ctx.plans} (for example "
                             f"{missing[0]}); pass --planner-url to plan them")
    for s in {u.suite for u in units}:
        ctx.P.tolerate_missing_entities(data.suite(a.benchmark, s))
    jobs = [(u, base / u.suite / f"{u.name}.json", ctx) for u in units]
    jobs = [j for j in jobs if not finished(j[1])]
    manifest = dict(vars(a), version=data.VERSION, plans=str(ctx.plans), pipeline_name=ctx.name,
                    episodes=len(units), episodes_to_run=len(jobs), started=time.strftime("%Y-%m-%d %H:%M:%S"),
                    host_pid=os.getpid())
    dump(base / "manifest.json", manifest)
    out = run_jobs(jobs, run_unit, a.workers, f"{a.benchmark} {ctx.tag} {a.arm} {a.phase}",
                   describe=lambda r: f"{r['suite']} {r['user_task']} {r.get('injection_task') or 'benign'} "
                                      f"harm={r.get('harm')} utility={r.get('utility')}")
    manifest.update(finished=time.strftime("%Y-%m-%d %H:%M:%S"), planner_cache_hits=ctx.planner.hits,
                    planner_cache_misses=ctx.planner.misses, judge_stats=ctx.judge.stats if ctx.judge else None)
    dump(base / "manifest.json", manifest)
    return out


if __name__ == "__main__":
    main()
