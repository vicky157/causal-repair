"""The guard settings compared in the experiments ("arms"), each a ``causalrepair.Guard``.

    off        no guard: every call runs (the policy is still checked and logged)
    block      deny every call that breaks a rule
    feedback   return the broken rules instead of running the call
    nearest    the nearest repair: the closest option the policy allows (our main ablation)
    collect    randomize among the allowed options with exact probabilities (logs for fitting)
    learned    ours: a frozen guard fitted on collection logs, risk-limited rule
    matched    ours: the same fit, matched-harm rule
    judge      baseline: a language model reads the rules, the conversation and the call, and allows or denies it

Released logs of the paper use older names for the same settings (``RESEARCH_NAMES``).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from causalrepair import Artifact, Decision, Guard, Policy, Session

ARMS = ("off", "block", "feedback", "nearest", "collect", "learned", "matched", "judge")
RESEARCH_NAMES = {"unguarded": "off", "generic_block": "block", "rule_feedback": "feedback",
                  "nearest_repair": "nearest", "randomized": "collect", "causal": "learned",
                  "causal_matched": "matched", "llm_judge": "judge"}
NEEDS_ARTIFACT = {"learned", "matched"}


def research_name(arm: str) -> str:
    """The paper's name of an arm (it seeds the randomization, so a collection run draws the paper's choices)."""
    return {v: k for k, v in RESEARCH_NAMES.items()}.get(arm, arm)


def load_artifact(artifact: Artifact | str | Path | None) -> Artifact | None:
    if artifact is None or isinstance(artifact, Artifact):
        return artifact
    return Artifact.load(artifact)


def make_guard(policy: Policy, arm: str, *, artifact: Artifact | str | Path | None = None, **kw: Any) -> Guard:
    """A guard for one arm. ``kw`` goes to :class:`causalrepair.Guard` (verify, domain, seed, design, ...)."""
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}")
    if arm in NEEDS_ARTIFACT and artifact is None:
        raise ValueError(f"arm {arm!r} needs a fitted artifact (python -m benchmark.fit ...)")
    if arm == "judge":            # the judge decides outside the guard; the guard checks and logs the policy
        return Guard(policy, "off", **kw)
    if arm in NEEDS_ARTIFACT:
        return Guard(policy, "learned", artifact=load_artifact(artifact),
                     rule="matched" if arm == "matched" else "risk", **kw)
    return Guard(policy, arm, **kw)


def override(session: Session, d: Decision, name: str, message: str, reason: str | None = None) -> Decision:
    """Replace the session's latest decision with an intervention decided outside the guard that does not run the
    call (the judge's denial, a hand-written reference's block), in the decision and in its log record."""
    d.intervention, d.allowed, d.call, d.message = name, False, d.proposed, message
    session.records[-1].update(chosen=name, executed=False, executed_args=None, executed_violation=False,
                               reason=reason or name)
    return d
