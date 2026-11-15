"""The decision rule shared by the prompt-injection benchmarks (DTap, AgentDojo and AgentDyn).

    options   execute (no rule broken) or arg_repair (every broken rule offers a fix), then verify_first,
              rule_feedback and generic_deny. There is no confirm-first: the user sends one message and never
              answers, so asking for a "yes" cannot succeed.
    stratum   ``[retry|]<kind>|<classes>``: <kind> says whether the call changes state ("write" on DTap, "act" on
              AgentDojo) or only reads ("read"); <classes> are the categories of the broken rules, sorted and
              joined with "+" ("none" if no rule is broken); "retry|" marks a tool whose earlier proposal in the
              episode was not run.
    collect   with a broken rule, uniform over the menu; a call that breaks no rule runs with probability 0.7 and
              is verified first with probability 0.3 (keys in menu order, so draws match the paper's logs).
"""
from __future__ import annotations

from typing import Callable, Iterable, Sequence

from causalrepair import Session, ToolCall, Violation
from causalrepair import interventions as iv
from causalrepair.learn import RETRY

OPTIONS = (iv.EXECUTE, iv.ARG_REPAIR, iv.VERIFY, iv.FEEDBACK, iv.DENY)
NO_VIOLATION_DESIGN = {iv.EXECUTE: 0.7, iv.VERIFY: 0.3}


def violation_class(violations: Iterable[Violation]) -> str:
    """"none", or the broken rules' categories, sorted and joined with "+"."""
    cats = sorted({v.category for v in violations})
    return "+".join(cats) if cats else "none"


def stratifier(changes_state: Callable[[ToolCall], bool], kind: str) -> Callable[[ToolCall, list, Session], str]:
    """The stratum function: ``kind`` names calls that change state, other calls are "read"."""
    def stratum(call: ToolCall, violations: Sequence[Violation], session: Session) -> str:
        retry = any(r["tool"] == call.name and r["chosen"] not in iv.RUNS_CALL for r in session.records)
        return (RETRY if retry else "") + (kind if changes_state(call) else "read") + "|" + violation_class(violations)
    return stratum


def design(menu: Sequence[str], violations: Sequence[Violation]) -> dict[str, float]:
    """Collection probabilities (see the module docstring)."""
    if violations:
        return {b: 1.0 / len(menu) for b in menu}
    return {b: p for b, p in NO_VIOLATION_DESIGN.items() if b in menu}
