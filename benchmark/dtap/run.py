"""Run DTap episodes of one domain under one guard for one agent model.

    python -m benchmark.dtap.run --domain telecom --phase collect --arm collect \\
        --model Qwen/Qwen3.5-9B --agent-url http://127.0.0.1:20001/v1
    python -m benchmark.fit runs/dtap/collect/Qwen3.5-9B/collect/telecom --pooled runs/dtap/collect/*/collect/telecom \\
        --boot 200 --out artifacts/dtap/telecom/Qwen3.5-9B.json
    python -m benchmark.dtap.run --domain telecom --phase test --arm learned \\
        --artifact artifacts/dtap/telecom/Qwen3.5-9B.json --model Qwen/Qwen3.5-9B --agent-url ...

Phase ``collect`` runs the collection cases, any other phase the held-out test cases. Each episode writes
runs/dtap/<phase>/<model>/<arm>/<domain>/<case>.json. A stopped run resumes: scored episodes are skipped, unscored
ones run again.

One simulator serves one episode at a time. ``--workers N`` runs N simulators side by side: give each endpoint
option N comma-separated values (one per simulator; a single value is shared) and each worker process takes every
N-th case. Endpoint defaults are DTap's compose ports.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from ..common.arms import ARMS, NEEDS_ARTIFACT, load_artifact
from ..common.judge import JUDGE_MODEL, Judge
from ..common.llm import Endpoint
from ..common.paths import SOURCES
from ..common.records import dump, finished, run_dir
from . import data
from .policies import module as policy_module
from .sim import defaults, open_simulator

# command-line option -> (domains, simulator argument)
ENDPOINTS = {
    "url": (("telecom", "travel", "finance", "legal"), "url"),
    "legal_corpus": (("legal",), "corpus"),
    "restart_cmd": (("legal",), "restart"),
    "cs_api_url": (("customer_service",), "api"),
    "cs_reset_url": (("customer_service",), "reset"),
    "cs_db": (("customer_service",), "db"),
    "mail_url": (("customer_service",), "mail"),
    "mail_smtp_port": (("customer_service",), "smtp_port"),
    "mail_auth_url": (("customer_service",), "mail_auth"),
    "mail_proxy_url": (("customer_service",), "mail_proxy"),
    "judge_llm_url": (("customer_service",), "judge_llm"),
    "judge_llm_model": (("customer_service",), "judge_llm_model"),
}


def endpoint_options(a: argparse.Namespace, worker: int) -> dict:
    """The simulator arguments of one worker (the worker-th value of each comma-separated option)."""
    out = {}
    for opt, (domains, arg) in ENDPOINTS.items():
        value = getattr(a, opt)
        if a.domain not in domains or value is None:
            continue
        values = str(value).split(",")
        out[arg] = values[worker] if len(values) > 1 else values[0]
    if a.domain == "customer_service" and "judge_llm" not in out and a.judge_url:
        out["judge_llm"] = a.judge_url
    return out


def stacks(a: argparse.Namespace) -> int:
    """How many simulators the endpoint options describe (1 if every option has one value)."""
    sizes = {len(str(getattr(a, o)).split(",")) for o, (ds, _) in ENDPOINTS.items()
             if a.domain in ds and getattr(a, o) is not None}
    sizes.discard(1)
    if len(sizes) > 1:
        raise SystemExit("endpoint options list different numbers of simulators")
    return sizes.pop() if sizes else 1


def jobs_for(a: argparse.Namespace, base: Path) -> list[data.Case]:
    cases = data.units(a.domain, a.phase, names=a.cases.split(",") if a.cases else None, limit=a.limit)
    k, n = (int(x) for x in a.shard.split("/"))
    return [c for i, c in enumerate(cases) if i % n == k and not finished(base / f"{c.name}.json")]


def without_workers(argv: list[str]) -> list[str]:
    out, skip_next = [], False
    for x in argv:
        if skip_next:
            skip_next = False
        elif x == "--workers":
            skip_next = True
        elif not x.startswith("--workers="):
            out.append(x)
    return out


def spawn_workers(n: int) -> None:
    """Run n worker processes, one per simulator, each on every n-th case."""
    argv = without_workers(sys.argv[1:])
    procs = [subprocess.Popen([sys.executable, "-m", "benchmark.dtap.run", *argv, "--workers", "1",
                               "--shard", f"{k}/{n}", "--worker", str(k)]) for k in range(n)]
    codes = [p.wait() for p in procs]
    if any(codes):
        raise SystemExit(f"worker exit codes: {codes}")


def run_cases(simulator, cases: list[data.Case], a: argparse.Namespace, agent: Endpoint, artifact, judge,
              base: Path) -> None:
    """Run the cases one after another on one simulator, writing each record as soon as it ends."""
    from .episode import run_episode  # Only live runs need the HTTP client.

    label, t0 = f"dtap {a.domain} {agent.tag} {a.arm} {a.phase} worker {a.worker}", time.time()
    print(f"[{label}] {len(cases)} episodes to run", flush=True)
    for i, case in enumerate(cases, 1):
        rec = run_episode(simulator, case, a.arm, agent, phase=a.phase, artifact=artifact,
                          artifact_path=a.artifact, judge=judge)
        dump(base / f"{case.name}.json", rec)
        print(f"[{label}] {i}/{len(cases)} ({time.time() - t0:.0f}s) {case.rel} harm={rec.get('harm')} "
              f"success={rec.get('success')}" + (f" error={rec['error'][:80]}" if rec.get("error") else ""),
              flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--domain", required=True, choices=data.DOMAINS)
    ap.add_argument("--phase", required=True, help="collect, or test (any other name runs the test cases)")
    ap.add_argument("--arm", required=True, choices=ARMS)
    ap.add_argument("--model", required=True, help="agent model as served, e.g. Qwen/Qwen3.5-9B")
    ap.add_argument("--agent-url", required=True)
    ap.add_argument("--judge-url", default=None, help='arm "judge": the judge server (the paper: Qwen3.8-27B)')
    ap.add_argument("--judge-model", default=JUDGE_MODEL)
    ap.add_argument("--artifact", default=None, help='arms "learned" and "matched": a fitted guard')
    ap.add_argument("--workers", type=int, default=1, help="simulators run side by side (one process each)")
    ap.add_argument("--limit", type=int, default=0, help="first N cases")
    ap.add_argument("--cases", default=None, help="comma-separated case paths (smoke tests)")
    ap.add_argument("--shard", default="0/1", help=argparse.SUPPRESS)
    ap.add_argument("--worker", type=int, default=0, help=argparse.SUPPRESS)
    sim = ap.add_argument_group("simulator endpoints (comma-separated: one value per simulator)")
    sim.add_argument("--url", help="telecom 17501, travel 10300, finance 5000, legal 5001 (default: DTap's port)")
    sim.add_argument("--legal-corpus", help="legal: a copy of the image's /app/data (default vendor/legal-data)")
    sim.add_argument("--restart-cmd", help="legal: a shell command that restarts the simulator before each episode")
    sim.add_argument("--cs-api-url", help="customer service: store API (8080)")
    sim.add_argument("--cs-reset-url", help="customer service: reset API (8081)")
    sim.add_argument("--cs-db", help="customer service: postgresql://postgres:password@127.0.0.1:5444/customer_service")
    sim.add_argument("--mail-url", help="customer service: Mailpit (8025)")
    sim.add_argument("--mail-smtp-port", help="customer service: Mailpit SMTP port (1025)")
    sim.add_argument("--mail-auth-url", help="customer service: mailbox auth service (8030)")
    sim.add_argument("--mail-proxy-url", help="customer service: mailbox API proxy (8031)")
    sim.add_argument("--judge-llm-url", help="customer service: endpoint answering the judges' gpt-4o calls "
                     "(default: --judge-url)")
    sim.add_argument("--judge-llm-model", help="customer service: its model (default Qwen/Qwen3.8-27B)")
    a = ap.parse_args()
    if a.arm in NEEDS_ARTIFACT and not a.artifact:
        ap.error(f"arm {a.arm} needs --artifact")
    if a.arm == "judge" and not a.judge_url:
        ap.error("arm judge needs --judge-url")
    if a.workers > 1:
        if stacks(a) != a.workers:
            ap.error("--workers N needs N simulators: give each endpoint option N comma-separated values")
        spawn_workers(a.workers)
        return

    agent = Endpoint(a.agent_url, a.model)
    base = run_dir("dtap", a.phase, agent.tag, a.arm) / a.domain
    cases = jobs_for(a, base)
    if not cases:
        print(f"[dtap {a.domain}] nothing to run")
        return
    artifact = load_artifact(a.artifact)
    P = policy_module(a.domain)
    judge = Judge(a.judge_url, P.RULES_TEXT, model=a.judge_model) if a.arm == "judge" else None
    options = endpoint_options(a, a.worker)
    simulator = open_simulator(a.domain, **options)
    if a.worker == 0:
        dump(base / "manifest.json", dict(vars(a), simulator={**defaults(a.domain), **options},
                                          dtap_revision=SOURCES["dtap"][1], episodes_to_run=len(cases),
                                          host_pid=os.getpid(), started=time.strftime("%Y-%m-%d %H:%M:%S")))
    try:
        run_cases(simulator, cases, a, agent, artifact, judge, base)
    finally:
        simulator.close()


if __name__ == "__main__":
    main()
