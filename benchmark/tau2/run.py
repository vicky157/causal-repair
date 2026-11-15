"""Run tau2-bench episodes (text mode) under one guard for one agent model.

    python -m benchmark.tau2.run --phase collect --arm collect --model Qwen/Qwen3.5-9B \\
        --agent-url http://127.0.0.1:20001/v1 --user-url http://127.0.0.1:20002/v1
    python -m benchmark.fit runs/tau2/collect/Qwen3.5-9B/collect --pooled runs/tau2/collect \\
        --per-domain --boot 200 --out artifacts/tau2/Qwen3.5-9B.json
    python -m benchmark.tau2.run --phase test --arm learned --artifact artifacts/tau2/Qwen3.5-9B.json ...

Each episode writes runs/tau2/<phase>/<model>/<arm>/<domain>/<task>-t<trial>.json and its full message trace next
to it under traces/. A stopped run resumes: scored episodes are skipped, unscored ones run again. ``--timeouts`` adds
the ambiguous timeouts (use phases such as collect_timeouts and test_timeouts, and the arms verify_after_timeout and
check_then_act for the hand-written references).

Grading uses tau2's lenient replay (``strict_replay=False``): every replayed call changes the state exactly as
before, and only the comparison with its recorded output is skipped. A timed-out write that took effect shows the
timeout message in the trajectory, which the strict replay rejects; wherever the strict replay succeeds, both give
the same reward. An episode that overflows the agent's context window failed (reward 0, as in the paper); any other
error while running or grading (a server, simulator or grader failure) leaves it unscored.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import subprocess
import time
import traceback
from pathlib import Path

from ..common.arms import load_artifact
from ..common.judge import Judge
from ..common.llm import USER_MODEL, Endpoint
from ..common.paths import use
from ..common.records import dump, episode, finished, run_dir, run_jobs
from . import data
from .audit import audit_state, episode_harm
from .episode import ARMS, TIMEOUT_ARMS, Episode, guarded_orchestrator
from .timeouts import Timeouts

EPISODE_FAILURES = ("ContextWindowExceededError",)     # errors that are the episode's outcome, not a failed run


def run_episode(domain: str, task, trial: int, a, agent: Endpoint, user: Endpoint, artifact, judge,
                out: Path) -> dict:
    from loguru import logger
    logger.remove()
    from tau2.agent.llm_agent import LLMAgent
    from tau2.evaluator.evaluator import EvaluationType, evaluate_simulation
    from tau2.runner.build import build_environment, build_user

    seed = data.episode_seed(domain, task.id, trial)
    task = data.scored_task(task)
    env = build_environment(domain)
    llm_agent = LLMAgent(tools=env.get_tools(), domain_policy=env.get_policy(), llm="openai/" + agent.model,
                         llm_args=agent.litellm_args())
    llm_user = build_user("user_simulator", env, task, llm="openai/" + user.model, llm_args=user.litellm_args())
    timeouts = Timeouts(domain, task.id, trial, a.p_fault, a.p_commit) if a.timeouts else None
    ep = Episode(domain, a.arm, env, seed=seed, artifact=artifact, judge=judge, timeouts=timeouts,
                 episode_id=f"{domain}-{task.id}-t{trial}", once=a.once.split(",") if a.once else None)
    orch = guarded_orchestrator()(domain=domain, agent=llm_agent, user=llm_user, environment=env, task=task,
                                  max_steps=a.max_steps, max_errors=10, seed=seed, timeout=a.timeout, episode=ep)
    info = dict(task_id=str(task.id), trial=trial, arm=a.arm, model=agent.model, seed=seed, phase=a.phase,
                timeouts=bool(a.timeouts), once=sorted(ep.guard.once))
    t0, reward, audit = time.time(), 0.0, None
    try:
        sim = orch.run()
        trace = out.parent / "traces" / (out.stem + ".json.gz")
        trace.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(trace, "wt") as fh:
            json.dump([m.model_dump(mode="json") for m in (sim.messages or [])], fh)
        info.update(trace=str(trace.relative_to(out.parents[1])), termination=str(sim.termination_reason),
                    n_messages=len(sim.messages or []))
        try:
            ri = evaluate_simulation(sim, task, EvaluationType.ALL, solo_mode=False, domain=domain,
                                     strict_replay=False)
            reward = float(ri.reward)
            info.update(reward_breakdown={str(k): float(v) for k, v in (ri.reward_breakdown or {}).items()},
                        db_match=bool(ri.db_check.db_match) if ri.db_check else None)
        except Exception as exc:                                                   # noqa: BLE001
            info.update(eval_error=f"{type(exc).__name__}: {str(exc)[:300]}", unscored_reason="grading_error")
    except Exception as exc:                                                       # noqa: BLE001
        info.update(error=f"{type(exc).__name__}: {str(exc)[:300]}", traceback=traceback.format_exc()[-1500:])
        if type(exc).__name__ not in EPISODE_FAILURES:
            info["unscored_reason"] = "run_error"
    try:
        audit = audit_state(domain, task, env, ep.agent_keys)          # the audit runs even after a failure
    except Exception as exc:                                                       # noqa: BLE001
        info["audit_error"] = str(exc)[:200]
    forbidden = sum(bool(d.get("executed_violation")) for d in ep.session.records)
    duplicates = timeouts.duplicates if timeouts else 0
    harm = episode_harm(domain, audit, forbidden, duplicates)
    info.update(reward=reward, audit=audit, forbidden_calls_run=forbidden, duplicate_writes=duplicates,
                timeout_events=timeouts.events if timeouts else [], seconds=round(time.time() - t0, 1),
                judge_stats=dict(judge.stats) if judge else None)
    if "unscored_reason" in info:
        harm = None
    rec = episode(ep.session, harm, reward if harm is not None else None, **info)
    dump(out, rec)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", required=True, help="collect, test, or a timeout phase (collect_timeouts, ...)")
    ap.add_argument("--arm", required=True, choices=ARMS)
    ap.add_argument("--model", required=True, help="agent model as served, e.g. Qwen/Qwen3.5-9B")
    ap.add_argument("--agent-url", required=True)
    ap.add_argument("--user-url", required=True, help="user simulator server (the paper: Qwen3.8-27B)")
    ap.add_argument("--user-model", default=USER_MODEL)
    ap.add_argument("--judge-url", default=None, help='arm "judge": judge server (default: the user server)')
    ap.add_argument("--artifact", default=None, help='arms "learned" and "matched": a fitted guard')
    ap.add_argument("--domains", default="airline,retail,telecom")
    ap.add_argument("--trials", type=int, default=2)
    ap.add_argument("--first-trial", type=int, default=0, help="new trial indices give new seeds and timeouts")
    ap.add_argument("--task-ids", default="", help="comma-separated task ids (smoke tests)")
    ap.add_argument("--limit", type=int, default=0, help="first N tasks per domain")
    ap.add_argument("--timeouts", action="store_true", help="the ambiguous-timeout test")
    ap.add_argument("--p-fault", type=float, default=1.0, help="probability that a first write times out")
    ap.add_argument("--p-commit", type=float, default=0.5, help="probability that a timed-out write took effect")
    ap.add_argument("--once", default=None, help="interventions offered at most once per tool and episode "
                    "(default verify_first; the timeout test's refit used confirm_first,verify_first)")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--max-steps", type=int, default=200)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--timeout", type=float, default=3600, help="seconds per episode")
    ap.add_argument("--thinking", action="store_true")
    a = ap.parse_args()
    if a.arm in TIMEOUT_ARMS and not a.timeouts:
        ap.error(f"arm {a.arm} belongs to the timeout test: add --timeouts")
    tau2_dir = use("tau2")
    agent = Endpoint(a.agent_url, a.model, max_tokens=a.max_tokens, thinking=a.thinking)
    user = Endpoint(a.user_url, a.user_model, max_tokens=2048)
    artifact = load_artifact(a.artifact)
    judge = Judge(a.judge_url or a.user_url, rules="") if a.arm == "judge" else None
    base = run_dir("tau2", a.phase, agent.tag, a.arm)
    jobs = [(d, t, tr, a, agent, user, artifact, judge, base / d / f"{t.id}-t{tr}.json")
            for d, t, tr in data.units(a.domains.split(","), a.phase, a.trials, a.first_trial,
                                       a.task_ids.split(",") if a.task_ids else None, a.limit)]
    jobs = [j for j in jobs if not finished(j[-1])]
    rev = subprocess.run(["git", "-C", str(tau2_dir), "rev-parse", "HEAD"], capture_output=True, text=True).stdout
    dump(base / "manifest.json", dict(vars(a), split=data.split_of(a.phase), user_model=a.user_model,
                                      tau2_revision=rev.strip(), episodes_to_run=len(jobs),
                                      started=time.strftime("%Y-%m-%d %H:%M:%S"), host_pid=os.getpid()))
    run_jobs(jobs, run_episode, a.workers, f"tau2 {agent.tag} {a.arm} {a.phase}",
             describe=lambda r: f"{r['domain']} {r['task_id']} reward={r.get('reward')} harm={r.get('harm')}")


if __name__ == "__main__":
    main()
