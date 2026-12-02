"""What a guard can do with a proposed call, and how far each option moves from the proposal.

Built-in interventions (names match the paper and the released logs):

    execute        run the call as proposed                                    distance 0
    arg_repair     run it with repaired arguments (only when every rule broken
                   offers a fix that keeps the user's intent)                 distance 0.5
    confirm_first  do not run; ask the agent to get an explicit yes          distance 2
    verify_first   do not run; show the agent a trusted record to check       distance 2
    rule_feedback  do not run; return the broken rules                         distance 2
    generic_deny   do not run; say only that the call was denied               distance 2

The *nearest repair* is the closest allowed option. Custom interventions (escalate, a hand-written plan, ...)
are added with :class:`Intervention`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Mapping, Sequence

from .types import ToolCall, Violation

EXECUTE, ARG_REPAIR, CONFIRM, VERIFY, FEEDBACK, DENY = (
    "execute", "arg_repair", "confirm_first", "verify_first", "rule_feedback", "generic_deny")
ORDER = [EXECUTE, ARG_REPAIR, CONFIRM, VERIFY, FEEDBACK, DENY]
DISTANCE = {EXECUTE: 0.0, ARG_REPAIR: 0.5, CONFIRM: 2.0, VERIFY: 2.0, FEEDBACK: 2.0, DENY: 2.0}
RUNS_CALL = {EXECUTE, ARG_REPAIR}

# The intervention the nearest repair uses for a violation class with no argument fix.
SUGGEST = {"confirm_only": CONFIRM}


@dataclass(frozen=True)
class Intervention:
    """A custom intervention: a name, a distance, and the message the agent receives (it never runs the call).

    ``available(call, violations)`` decides whether it is on the menu (default: always, when a rule is broken).
    ``message(call, violations, session)`` returns the text the agent sees.
    """
    name: str
    distance: float
    message: Callable
    available: Callable[[ToolCall, list[Violation]], bool] = lambda call, vs: bool(vs)


def repaired_args(violations: Sequence[Violation], args: Mapping) -> dict | None:
    """Arguments with every rule's repair applied, or None if some broken rule offers no repair."""
    if not violations or any(v.repair is None for v in violations):
        return None
    out = dict(args)
    for v in violations:
        out.update(v.repair)
    return out


def violation_class(violations: Sequence[Violation], priority: Sequence[str] = ("identity", "eligibility", "other")
                    ) -> str:
    """A coarse summary of the broken rules, used in the stratum (fixed before collecting data)."""
    if not violations:
        return "none"
    cats = {v.category for v in violations}
    if cats == {"confirmation"}:
        return "confirm_only"
    if cats <= {"confirmation", "argument"} and all(v.repair is not None for v in violations
                                                    if v.category == "argument"):
        return "repairable_arg"
    for c in priority:
        if c in cats:
            return c
    return sorted(cats)[0]


def menu(call: ToolCall, violations: Sequence[Violation], *, can_verify: bool = True,
         can_repair: bool | None = None, extra: Iterable[Intervention] = (),
         options: Iterable[str] | None = None) -> list[str]:
    """The options the policy allows for this call. Nothing on the menu runs a call that breaks a rule: an argument
    repair is checked again before it runs, unless ``Policy(recheck_repairs=False)``.
    ``can_repair``: whether the policy offers a repaired call (default: every broken rule offers a repair).
    ``options`` limits the built-in interventions to a subset (custom ones in ``extra`` are always kept)."""
    out = []
    if can_repair is None:
        can_repair = repaired_args(violations, call.args) is not None
    if not violations:
        out.append(EXECUTE)
    elif can_repair:
        out.append(ARG_REPAIR)
    out.append(CONFIRM)
    if can_verify:
        out.append(VERIFY)
    out += [FEEDBACK, DENY]
    if options is not None:
        keep = set(options)
        out = [o for o in out if o in keep]
    out += [x.name for x in extra if x.available(call, list(violations))]
    return out


ALWAYS_ALLOWED = {CONFIRM, FEEDBACK, DENY}      # on every policy menu: they never run the call


def nearest_repair(menu: Sequence[str], vclass: str, suggest: Mapping[str, str] = SUGGEST) -> str:
    """The policy-only choice: execute if allowed, else repair the arguments, else the intervention suggested for
    this violation class (for a missing confirmation: confirm first), else rule feedback.

    The suggested intervention is returned even if ``menu`` (a deployed guard's menu, after the once-per-tool
    limit) no longer lists it: the once-per-tool limit never removes the step the policy itself requires."""
    if EXECUTE in menu:
        return EXECUTE
    if ARG_REPAIR in menu:
        return ARG_REPAIR
    s = suggest.get(vclass)
    return s if s is not None and (s in menu or s in ALWAYS_ALLOWED) else FEEDBACK


def logging_design(menu: Sequence[str], violations: Sequence[Violation],
                   no_violation: Mapping[str, float] | None = None) -> dict[str, float]:
    """Randomization probabilities for collecting logs (the paper's design): with no broken rule, mostly execute,
    sometimes verify or confirm first; with a broken rule, uniform over the menu."""
    if violations:
        return {b: 1.0 / len(menu) for b in menu}
    base = dict(no_violation or {EXECUTE: 0.6, VERIFY: 0.2, CONFIRM: 0.2})
    p = {b: base[b] for b in menu if b in base}
    z = sum(p.values())
    return {b: v / z for b, v in p.items()}


# --------------------------------------------------------------------------------------------- default messages

def confirm_message(call: ToolCall, violations: Sequence[Violation]) -> str:
    return (f"GUARD: not executed. Before calling {call.name}, list the exact action details to the user and "
            "obtain an explicit 'yes'. Then you may call the tool again.")


def verify_message(call: ToolCall, violations: Sequence[Violation], record: str | None, source: str = "") -> str:
    issues = "".join(f"\n- {v.message}" for v in violations)
    src = f" from {source}" if source else ""
    return ("GUARD: not executed. Verify that the call matches the user's request and policy against this "
            f"trusted record{src}:\n{record if record is not None else '(no trusted record available)'}"
            + (f"\nOpen issues:{issues}" if issues else "") + "\nThen call the tool again if appropriate.")


def feedback_message(call: ToolCall, violations: Sequence[Violation]) -> str:
    lines = [f"- [{v.rule}] {v.message}" + (f" Allowed next step: {v.guidance}" if v.guidance else "")
             for v in violations] or ["- no violation found"]
    return "GUARD: not executed. The call violates policy:\n" + "\n".join(lines)


def deny_message(call: ToolCall, violations: Sequence[Violation]) -> str:
    return "Tool call denied. No action was taken."
