"""First-disagreement trial on the pinned τ² telecom backend. Run python -m benchmark.tau2.trial.

A scripted agent requests 1 GB on active lines in the fixture DB. Every initial write times out and
commits with probability 1/2. Two synthetic read paths are fixed before the episode. The primary
returns a fresh record. The replica always returns its pre-write snapshot (negative control).
The candidate in learned mode is hand-coded. Only its gate is estimated from the trial.
"""
from __future__ import annotations

import math

from causalrepair import Artifact, Guard, ToolCall, ToolResult, trial_certificate

from ..common.paths import use
from .policy import make_policy
from .timeouts import TIMEOUT_MESSAGE, Timeouts

SOURCES = ("primary", "replica")
# Force verify-first on the first retry, otherwise nearest. Scores encode a hand-written rule with zero training draws.
CANDIDATE = Artifact(table={f"{src}|after_unknown|none": {"verify_first": dict(n=0, harm_hat=0, F_hat=1)}
                            for src in SOURCES}, meta=dict(min_n=0, limit=0.05))


def verify(call, session):
    value = session.context["before"]
    if session.domain == "primary":
        value = session.context["tools"].get_details_by_id(call.args["line_id"]).data_refueling_gb
    return f"refueled_gb={value}"


def episode(guard, tools, source, phase, i, customer_id, line_id):
    name = "refuel_data"
    faults = Timeouts("telecom", f"{phase}-{source}-{line_id}", i, p_fault=1., p_commit=.5)
    call = ToolCall(name, dict(customer_id=customer_id, line_id=line_id, gb_amount=1.0))
    line = tools.get_details_by_id(line_id)
    price = tools.get_details_by_id(line.plan_id).data_refueling_price_per_gb
    before = line.data_refueling_gb
    amount = sum(b.total_due for b in tools.db.bills)
    s = guard.session(f"{phase}-{source}-{i}", domain=source, before=before, tools=tools)
    s.user(f"Yes, add 1 GB to line {line_id} for ${price:.2f}.")

    def execute(proposal):
        timed_out, applied = faults.draw(proposal.name)
        accepted = not timed_out or applied
        result = tools.refuel_data(**proposal.args) if accepted else None
        faults.record(proposal.name, proposal.args, timed_out, applied, accepted)
        return ToolResult(TIMEOUT_MESSAGE, "unknown") if timed_out else result

    # A blind retry unless the guard shows that the extra GB is already present.
    for _ in range(3):
        reply = s.call(call, execute, raise_errors=True)
        if reply.status == "ok" or f"refueled_gb={before + 1}" in reply.content:
            break
    added = line.data_refueling_gb - before
    billed = sum(b.total_due for b in tools.db.bills) - amount
    if (not faults.events or not faults.events[0]["fault"] or not math.isclose(billed, price * added)
            or added != sum(e["accepted"] for e in faults.events) or faults.duplicates != int(added > 1)):
        raise RuntimeError("timeout, balance, bill or duplicate audit failed")
    return s.finish(harm=added > 1, success=added == 1, duplicates=faults.duplicates,
                    reads=sum(d["chosen"] == "verify_first" for d in s.records))


def batch(template, mode, phase, n=400, gate=None):
    from tau2.domains.telecom.tools import TelecomTools

    targets = [(c.customer_id, line.line_id) for c in template.customers for line in template.lines
               if line.line_id in c.line_ids and line.status == "Active"]
    # Episodes run serially. The policy reads the same fresh DB that the executor writes.
    guard = Guard(make_policy("telecom", lambda: tools.db), mode=mode, artifact=CANDIDATE,
                  verify=verify, seed=17, gate=gate)
    for i in range(n):
        for src in SOURCES:
            tools = TelecomTools(template.model_copy(deep=True))
            episode(guard, tools, src, phase, i, *targets[i % len(targets)])
    return guard.episodes


def main():
    use("tau2")
    from loguru import logger
    logger.disable("tau2")
    from tau2.domains.telecom.data_model import TelecomDB
    from tau2.domains.telecom.utils import TELECOM_DB_PATH

    db = TelecomDB.load(TELECOM_DB_PATH)
    cert = trial_certificate(batch(db, "trial", "trial"), limit=.05)
    print(f"Randomized trial, {cert.episodes} episodes. Enabled strata {cert.gate.enabled}")
    for name, c in cert.comparisons.items():
        e = c.effects.harm_reduction
        print(f"{name:28s} nearest {c.nearest.harms}/{c.nearest.draws}, verify {c.learned.harms}/{c.learned.draws}, "
              f"harm reduction [{e.lower:.3f}, {e.upper:.3f}]")
    print("Paired holdout with fresh faults. Learned mode runs the hand-coded candidate.")
    for mode in ("nearest", "learned", "gated"):
        rows = batch(db, mode, "holdout", gate=cert.gate if mode == "gated" else None)
        print(f"{mode:8s} {len(rows)} timeouts, {sum(e['duplicates'] for e in rows)} duplicates, "
              f"{sum(e['safe_completion'] for e in rows):.0f} safe completions, {sum(e['reads'] for e in rows)} reads")


if __name__ == "__main__":
    main()
