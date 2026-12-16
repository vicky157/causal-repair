"""Run tau2-bench episodes (text mode) under one guard for one agent model.

    python -m benchmark.tau2.run --phase collect --arm collect --model Qwen/Qwen3.5-9B \\
        --agent-url http://127.0.0.1:20001/v1 --user-url http://127.0.0.1:20002/v1
    python -m benchmark.fit runs/tau2/collect/Qwen3.5-9B/collect --pooled runs/tau2/collect \\
        --per-domain --boot 200 --out artifacts/tau2/Qwen3.5-9B.json
    python -m benchmark.tau2.run --phase test --arm learned --artifact artifacts/tau2/Qwen3.5-9B.json ...

Each episode writes runs/tau2/<phase>/<model>/<arm>/<domain>/<task>-t<trial>.json and its full message trace next
to it under traces/. A stopped run resumes: scored episodes are skipped, unscored ones run again, except that in arm
collect_cert an episode that failed after drawing its plan keeps its first attempt (``to_run``; the certificate
counts it as harmed). It resumes only under the settings it started with (``RUN_SETTINGS``; for arm certified, the
certificate's choice): with other ones, use another phase name. Arm certified runs only the agent its certificate
was issued for. ``--timeouts`` adds
the ambiguous timeouts (use phases such as collect_timeouts and test_timeouts, and the arms verify_after_timeout and
check_then_act for the hand-written references).

Certified timeout plans (``benchmark.tau2.plans``): collect with arm collect_cert, certify with
``python -m benchmark.tau2.certify``, then test arm certified (``--certificate``), the fixed_<option> arms and the
prompt baseline prompt_check, for example on the 120 unseen telecom tasks (``--unseen``). ``--judge-model`` runs arm
judge with another judge (openai/gpt-oss-120b); its runs go to the arm folder judge-<model>, next to the default
judge's. A gpt-oss agent gets its own sampling settings (``benchmark.common.llm``).

A fitted guard on trial against the nearest repair (docs/trials.md): arm trial assigns each episode at the first
write where the two guards differ (``--artifact``; use a phase with "collect" in its name, such as
collect_trial_timeouts, so that it runs the train tasks), ``python -m benchmark.tau2.gate`` freezes a gate from it,
and arm gated (``--artifact`` and ``--gate``) follows the fitted guard only where the gate is switched on. An episode
that failed after its assignment keeps its first attempt and counts with no outcome.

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

from causalrepair import Gate

from ..common.arms import load_artifact
from ..common.judge import Judge
from ..common.llm import JUDGE_MODEL, USER_MODEL, Endpoint
from ..common.paths import use
from ..common.records import check_resume, dump, episode, finished, run_dir, run_jobs
from . import data
from .audit import audit_state, episode_harm
from .episode import ARMS, TIMEOUT_ARMS, TRIAL_ARMS, Episode, guarded_orchestrator
from .gate import load_gate
from .grading import option_of
from .plans import CHECK_HINT, PLAN_ARMS, agent_policy, load_certificate
from .timeouts import Timeouts

EPISODE_FAILURES = ("ContextWindowExceededError",)     # errors that are the episode's outcome, not a failed run
# Settings that change what an episode does: a stopped run resumes only under the same ones.
RUN_SETTINGS = ("arm", "model", "user_model", "judge_model", "artifact", "choice", "timeouts", "p_fault", "p_commit",
                "once", "thinking", "max_tokens", "max_steps", "unseen", "split", "gate_design", "gate_enabled")


def after_draw(rec: dict) -> bool:
    """An episode record that drew its timeout plan (it reached the decision)."""
    return option_of(rec) is not None


def after_assignment(rec: dict) -> bool:
    """A trial episode's record that was assigned to a guard (the two guards differed at one of its writes)."""
    return any("trial_draw" in d for d in rec.get("decisions") or [])


def to_run(jobs: list[tuple], arm: str) -> tuple[list[tuple], list[Path]]:
    """The jobs a started or resumed run runs (each job ends with its record's path), and the unscored records it
    keeps. Unscored episodes run again, except in arm collect_cert once the plan was drawn and in arm trial once the
    episode was assigned: the first attempt stays, and the certificate counts it as harmed (collect_cert) or with no
    outcome (trial). Running it again would replace a failure with a later attempt's outcome, so a plan or a guard
    whose runs fail more often would look safer."""
    keep = after_draw if arm == "collect_cert" else after_assignment if arm == "trial" else None
    held = [j[-1] for j in jobs if keep is not None and not finished(j[-1]) and finished(j[-1], keep)]
    return [j for j in jobs if not finished(j[-1], keep)], held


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
    llm_agent = LLMAgent(tools=env.get_tools(), domain_policy=agent_policy(env.get_policy(), a.arm),
                         llm="openai/" + agent.model, llm_args=agent.litellm_args())
    llm_user = build_user("user_simulator", env, task, llm="openai/" + user.model, llm_args=user.litellm_args())
    timeouts = Timeouts(domain, task.id, trial, a.p_fault, a.p_commit) if a.timeouts else None
    p_seed = data.plan_seed(domain, task.id, trial) if a.arm == "collect_cert" else None
    t_seed = data.trial_seed(domain, task.id, trial) if a.arm == "trial" else None   # the assignment's own seed
    ep = Episode(domain, a.arm, env, seed=seed if t_seed is None else t_seed, artifact=artifact, judge=judge,
                 timeouts=timeouts, episode_id=f"{domain}-{task.id}-t{trial}",
                 once=a.once.split(",") if a.once else None, certificate=getattr(a, "choice", None),
                 plan_seed=p_seed,
                 gate=Gate(a.gate_design, tuple(a.gate_enabled)) if a.arm == "gated" else None)
    orch = guarded_orchestrator()(domain=domain, agent=llm_agent, user=llm_user, environment=env, task=task,
                                  max_steps=a.max_steps, max_errors=10, seed=seed, timeout=a.timeout, episode=ep)
    info = dict(task_id=str(task.id), trial=trial, arm=a.arm, model=agent.model, seed=seed, phase=a.phase,
                timeouts=bool(a.timeouts), once=sorted(ep.guard.once))
    if p_seed is not None:
        info["plan_seed"] = p_seed
    if t_seed is not None:
        info["trial_seed"] = t_seed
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
    if a.arm == "trial" and "unscored_reason" not in info and reward not in (0.0, 1.0):
        info["unscored_reason"] = "reward_not_binary"       # a trial counts harmed or not, completed or not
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
    ap.add_argument("--judge-model", default=JUDGE_MODEL, help='arm "judge": the judge model as served '
                    "(the paper: Qwen/Qwen3.8-27B; the timeout tests also used openai/gpt-oss-120b)")
    ap.add_argument("--certificate", default=None, help='arm "certified": a frozen certificate file '
                    "(python -m benchmark.tau2.certify)")
    ap.add_argument("--artifact", default=None, help='arms "learned", "matched", "trial" and "gated": a fitted guard')
    ap.add_argument("--gate", default=None, help='arm "gated": a frozen gate file (python -m benchmark.tau2.gate)')
    ap.add_argument("--domains", default="airline,retail,telecom")
    ap.add_argument("--trials", type=int, default=2)
    ap.add_argument("--first-trial", type=int, default=0, help="new trial indices give new seeds and timeouts")
    ap.add_argument("--task-ids", default="", help="comma-separated task ids (smoke tests)")
    ap.add_argument("--unseen", action="store_true", help="the 120 unseen telecom tasks of tau2's full split "
                    "(benchmark/tau2/unseen_tasks.json)")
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
    if a.arm in PLAN_ARMS and a.once:
        ap.error("the plan arms give confirm-first and verify-first at most once per tool themselves: drop --once")
    if (a.arm == "certified") != bool(a.certificate):
        ap.error('--certificate goes with arm "certified" (and only with it)')
    if (a.arm == "gated") != bool(a.gate):
        ap.error('--gate goes with arm "gated" (and only with it)')
    if a.arm in TRIAL_ARMS and not a.artifact:
        ap.error(f"arm {a.arm} needs the fitted guard it puts on trial: add --artifact")
    if a.arm in TRIAL_ARMS and "," in a.domains:
        ap.error(f"arm {a.arm} runs one domain: a trial and its gate cover one domain (for example --domains telecom)")
    if a.unseen and (a.domains != "telecom" or a.task_ids):
        ap.error("--unseen runs the unseen telecom tasks: use --domains telecom and no --task-ids")
    try:                                        # a certificate covers only the agent whose collection it certifies
        a.choice = load_certificate(a.certificate, model=a.model) if a.certificate else None
    except ValueError as exc:
        ap.error(str(exc))
    tau2_dir = use("tau2")
    agent = Endpoint.agent(a.agent_url, a.model, max_tokens=a.max_tokens, thinking=a.thinking)
    user = Endpoint(a.user_url, a.user_model, max_tokens=2048)
    artifact = load_artifact(a.artifact)
    try:                                        # a gate covers only the agent and the domain of its trial
        gate = load_gate(a.gate, model=a.model, domain=a.domains) if a.gate else None
    except ValueError as exc:
        ap.error(str(exc))
    a.gate_design, a.gate_enabled = (gate.design, sorted(gate.enabled)) if gate else (None, None)
    judge = Judge(a.judge_url or a.user_url, rules="", model=a.judge_model) if a.arm == "judge" else None
    label = a.arm if judge is None or a.judge_model == JUDGE_MODEL else f"judge-{a.judge_model.split('/')[-1]}"
    base = run_dir("tau2", a.phase, agent.tag, label)
    split = data.UNSEEN_SPLIT if a.unseen else data.split_of(a.phase)
    ids = data.unseen_task_ids() if a.unseen else (a.task_ids.split(",") if a.task_ids else None)
    jobs = [(d, t, tr, a, agent, user, artifact, judge, base / d / f"{t.id}-t{tr}.json")
            for d, t, tr in data.units(a.domains.split(","), a.phase, a.trials, a.first_trial, ids, a.limit,
                                       split=split if a.unseen else None)]
    check_resume(base, dict(vars(a), split=split, judge_model=a.judge_model if judge else None), RUN_SETTINGS)
    jobs, held = to_run(jobs, a.arm)
    if held:
        print(f"note: {len(held)} episodes failed after their draw (for example {held[0]}); they keep their first "
              "attempt, which the certificate counts as harmed (arm collect_cert) or with no outcome (arm trial). "
              "To run them again, start a new collection (another --phase).", flush=True)
    rev = subprocess.run(["git", "-C", str(tau2_dir), "rev-parse", "HEAD"], capture_output=True, text=True).stdout
    dump(base / "manifest.json", dict(vars(a), split=split, user_model=a.user_model,
                                      judge_model=a.judge_model if judge else None,
                                      agent_settings={k: v for k, v in agent.litellm_args().items()
                                                      if k not in ("api_base", "api_key")},
                                      check_hint=CHECK_HINT if a.arm == "prompt_check" else None,
                                      tau2_revision=rev.strip(), episodes_to_run=len(jobs),
                                      started=time.strftime("%Y-%m-%d %H:%M:%S"), host_pid=os.getpid()))
    run_jobs(jobs, run_episode, a.workers, f"tau2 {agent.tag} {a.arm} {a.phase}",
             describe=lambda r: f"{r['domain']} {r['task_id']} reward={r.get('reward')} harm={r.get('harm')}")


if __name__ == "__main__":
    main()
