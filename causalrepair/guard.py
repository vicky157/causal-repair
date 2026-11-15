"""The guard: review each proposed tool call, repair it when the policy requires, and log what happened.

    guard = Guard(policy, mode="nearest", verify=read_record)
    s = guard.session()
    s.user("Please refund order 42.")
    reply = s.run(ToolCall("refund", {"order_id": 42}), refund)     # reviewed, then run or replaced
    ...
    episode = s.finish(harm=0, success=1)                            # one log record for Artifact.fit

Modes:
    "off"       run everything (baseline; still logs which calls broke a rule)
    "block"     deny every call that breaks a rule
    "feedback"  return the broken rules instead of running
    "nearest"   the nearest repair: the closest option the policy allows (no data needed)
    "collect"   randomize among the allowed options and log exact probabilities (to fit a learned guard)
    "learned"   choose with a frozen ``Artifact`` fitted on collected logs
A custom ``chooser(stratum, menu, violations, session) -> intervention`` replaces the mode's choice.

Every call must pass through ``Session.review`` (``run`` and ``tools`` do this for you). A call that bypasses the
session is outside every guarantee.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from . import interventions as iv
from .learn import RETRY, UNKNOWN, Artifact, default_nearest
from .policy import Policy
from .types import Decision, Event, ToolCall, Trace, Violation

MODES = ("off", "block", "feedback", "nearest", "collect", "learned")
UNKNOWN_MESSAGE = "Error: the request timed out. The server did not confirm whether the operation was applied."


@dataclass
class Reply:
    """What a guarded tool call returns to the agent."""
    content: Any
    decision: Decision
    status: str          # "ok", "error", "unknown" or "blocked"


class Guard:
    """Configuration shared by all episodes (sessions).

    policy        the trusted rules (:class:`Policy`)
    mode          see the module docstring
    artifact      a frozen :class:`Artifact` (mode "learned"); ``rule`` is "risk" or "matched"
    verify        ``verify(call, session) -> str | None``: a trusted read of the call's target, shown to the agent
                  by verify-first. Without it, verify-first is not offered.
    verify_source name of the trusted read, shown in the message (for example "get_order"), or a function
                  ``verify_source(call) -> str`` when it depends on the tool
    domain        a fixed first field of every stratum (enables per-domain limits when fitting)
    tool_class    ``tool_class(call) -> str | None``: an optional stratum field (for example "write")
    stratify      ``stratify(call, violations, session) -> str``: replaces the default stratum entirely
    once          interventions offered at most once per tool and episode in deployed modes (default: the
                  artifact's own setting in mode "learned", else verify-first only). Names, or one string of
                  comma-separated names
    extra         custom :class:`~causalrepair.interventions.Intervention` objects
    options       the built-in interventions this guard may use (default: all six). It must keep "execute" and
                  at least one of "rule_feedback" and "generic_deny". When a mode's usual choice is left out,
                  the guard gives rule feedback instead, or else denies the call
    design        ``design(menu, violations) -> {intervention: probability}`` for mode "collect"
    is_unknown    ``is_unknown(exception_or_result) -> bool``: when a call's effect is unknown (default:
                  ``TimeoutError``). The next proposal of that tool sees "after_unknown" in its stratum.
    seed          seed of the randomization in mode "collect"
    """

    def __init__(self, policy: Policy, mode: str = "nearest", *, artifact: Artifact | None = None,
                 rule: str = "risk", verify: Callable[[ToolCall, "Session"], str | None] | None = None,
                 verify_source: str | Callable[[ToolCall], str] = "", domain: str | None = None,
                 tool_class: Callable[[ToolCall], str | None] | None = None,
                 stratify: Callable[[ToolCall, list[Violation], "Session"], str] | None = None,
                 once: Iterable[str] | None = None, extra: Iterable[iv.Intervention] = (),
                 options: Iterable[str] | None = None,
                 design: Callable[[Sequence[str], Sequence[Violation]], Mapping[str, float]] = iv.logging_design,
                 chooser: Callable[[str, list[str], list[Violation], "Session"], str] | None = None,
                 is_unknown: Callable[[Any], bool] = lambda x: isinstance(x, TimeoutError),
                 unknown_message: str = UNKNOWN_MESSAGE, seed: int | None = None) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if mode == "learned" and artifact is None:
            raise ValueError('mode "learned" needs a fitted Artifact')
        if rule not in ("risk", "matched"):
            raise ValueError('rule must be "risk" or "matched"')
        self.policy, self.mode, self.artifact, self.rule = policy, mode, artifact, rule
        self.verify, self.verify_source = verify, verify_source
        self.domain, self.tool_class, self.stratify = domain, tool_class, stratify
        self.extra = {x.name: x for x in extra}
        if once is None:                               # a frozen guard keeps the limit it was fitted with
            once = artifact.meta.get("once", [iv.VERIFY]) if artifact is not None else [iv.VERIFY]
        if isinstance(once, str):
            once = [x.strip() for x in once.split(",") if x.strip()]
        self.once = frozenset(once)
        if not self.once <= set(iv.ORDER) | set(self.extra):
            raise ValueError(f"unknown interventions in once: {sorted(self.once - set(iv.ORDER) - set(self.extra))}")
        self.options = frozenset(options) if options is not None else None
        if self.options is not None:
            if not self.options <= set(iv.ORDER):
                raise ValueError(f"unknown interventions in options: {sorted(self.options - set(iv.ORDER))}")
            if iv.EXECUTE not in self.options or not self.options & {iv.FEEDBACK, iv.DENY}:
                raise ValueError('options must include "execute" and "rule_feedback" or "generic_deny"')
        self.design, self.chooser = design, chooser
        self.is_unknown, self.unknown_message = is_unknown, unknown_message
        self.rng = np.random.default_rng(seed)
        self.episodes: list[dict] = []

    def session(self, episode_id: str | None = None, domain: str | None = None, **context: Any) -> Session:
        """Start one episode. ``context`` holds anything your rules or trusted reads need (``session.context``)."""
        return Session(self, episode_id or uuid.uuid4().hex[:12], domain if domain is not None else self.domain,
                       context)

    def distance(self, name: str) -> float:
        return self.extra[name].distance if name in self.extra else iv.DISTANCE[name]


class Session:
    """One episode: the trace the guard reads, its decisions, and the episode's outcome."""

    def __init__(self, guard: Guard, episode_id: str, domain: str | None, context: dict | None = None) -> None:
        self.guard, self.id, self.domain = guard, episode_id, domain
        self.context = dict(context or {})
        self.trace = Trace()
        self.records: list[dict] = []
        self.last: Decision | None = None

    # ---- what happened outside tool calls
    def user(self, text: str) -> None:
        """Record a user message (the guard trusts what the user says)."""
        self.trace.add(Event("user", text))

    def assistant(self, text: str) -> None:
        """Record an agent message (kept for context; never read as a fact)."""
        self.trace.add(Event("assistant", text))

    # ---- the guard's decision
    def stratum(self, call: ToolCall, violations: list[Violation]) -> str:
        g = self.guard
        if g.stratify is not None:
            return g.stratify(call, violations, self)
        parts = [p for p in (self.domain, g.tool_class(call) if g.tool_class else None) if p]
        if self.trace.last_status(call.name) == "unknown":
            parts.append(UNKNOWN)
        parts.append(iv.violation_class(violations))
        blocking = lambda b: b not in iv.RUNS_CALL  # noqa: E731
        retry = any(r["tool"] == call.name and blocking(r["chosen"]) for r in self.records)
        return (RETRY if retry else "") + "|".join(parts)

    def review(self, call: ToolCall | str, args: Mapping[str, Any] | None = None) -> Decision:
        """Decide what to do with a proposed call. Nothing runs here."""
        g = self.guard
        call = call if isinstance(call, ToolCall) else ToolCall(call, args or {})
        if not g.policy.is_guarded(call):
            d = Decision(iv.EXECUTE, True, call, call, None, [], "", [iv.EXECUTE], iv.EXECUTE, reason="not guarded")
            self.last = d
            return d
        vs = g.policy.check(call, self.trace)
        vclass = iv.violation_class(vs)
        fixed = g.policy.repair(call, vs) if vs else None
        full = iv.menu(call, vs, can_verify=g.verify is not None, can_repair=fixed is not None,
                       extra=g.extra.values(), options=g.options)
        used = {r["chosen"] for r in self.records if r["tool"] == call.name and r["chosen"] in g.once}
        target = [b for b in full if b not in used]
        stratum = self.stratum(call, vs)

        def offered(b: str) -> str:                   # a choice this guard does not offer: feedback, else deny
            return b if b in full else (iv.FEEDBACK if iv.FEEDBACK in full else iv.DENY)

        nearest = offered(iv.nearest_repair(target, vclass))
        prop, reason = 1.0, g.mode
        if g.chooser is not None:
            b, reason = g.chooser(stratum, target, vs, self), "custom"
        elif g.mode == "off":
            b = iv.EXECUTE
        elif g.mode == "block":
            b = iv.EXECUTE if not vs else offered(iv.DENY)
        elif g.mode == "feedback":
            b = iv.EXECUTE if not vs else offered(iv.FEEDBACK)
        elif g.mode == "nearest":
            b = nearest
        elif g.mode == "collect":
            probs = dict(g.design(full, vs))
            keys = list(probs)
            b = keys[g.rng.choice(len(keys), p=np.array([probs[k] for k in keys]))]
            prop = probs[b]
        else:
            b, reason = g.artifact.choose(stratum, target, g.rule,
                                          nearest=lambda st, m: offered(default_nearest(st, m)))
        if b not in full and not (g.mode == "off" and b == iv.EXECUTE):
            raise ValueError(f"chooser picked {b!r}, which is not on the menu {full}")
        to_run = call
        if b == iv.ARG_REPAIR:                        # the repaired call must itself pass the policy
            to_run = call.with_args(fixed)
            if g.policy.recheck_repairs and g.policy.check(to_run, self.trace):
                b, to_run, reason = offered(iv.FEEDBACK), call, "repair still breaks a rule"
        allowed = b in iv.RUNS_CALL
        d = Decision(b, allowed, to_run, call, None if allowed else self._message(b, call, vs), vs, stratum, full,
                     nearest, prop, reason)
        rec = d.record()
        rec.update(target_menu=target, executed_violation=bool(vs) and allowed and b == iv.EXECUTE,
                   index=len(self.records))
        self.records.append(rec)
        self.trace.add(Event("guard", rec, call))
        self.last = d
        return d

    def _message(self, b: str, call: ToolCall, vs: list[Violation]) -> str:
        g = self.guard
        if b in g.extra:
            return g.extra[b].message(call, vs, self)
        if b == iv.CONFIRM:
            return iv.confirm_message(call, vs)
        if b == iv.VERIFY:
            source = g.verify_source(call) if callable(g.verify_source) else g.verify_source
            return iv.verify_message(call, vs, g.verify(call, self) if g.verify else None, source)
        if b == iv.FEEDBACK:
            return iv.feedback_message(call, vs)
        return iv.deny_message(call, vs)

    # ---- running calls through the guard
    def run(self, call: ToolCall | str, fn: Callable[..., Any], args: Mapping[str, Any] | None = None) -> Reply:
        """Review a call and, if allowed, run ``fn(**arguments)``. Returns what the agent should see."""
        d = self.review(call, args)
        if not d.allowed:
            return Reply(d.message, d, "blocked")
        g = self.guard
        try:
            out, status = fn(**d.call.args), "ok"
            if g.is_unknown(out):
                status = "unknown"
        except Exception as exc:                       # the tool failed or its effect is unknown
            status = "unknown" if g.is_unknown(exc) else "error"
            out = g.unknown_message if status == "unknown" else f"Error: {exc}"
        self.observe(d.call, out, status)
        return Reply(out, d, status)

    def observe(self, call: ToolCall | str, result: Any, status: str = "ok",
                args: Mapping[str, Any] | None = None) -> None:
        """Record a call that ran outside :meth:`run` and its result: use it when your framework executes the
        tools itself (call :meth:`review` first for a guarded call, then run ``decision.call`` and report it
        here). ``status`` is "ok", "error", or "unknown" when the call may or may not have taken effect."""
        if status not in ("ok", "error", "unknown"):
            raise ValueError('status must be "ok", "error" or "unknown"')
        call = call if isinstance(call, ToolCall) else ToolCall(call, args or {})
        self.trace.add(Event("call", None, call))
        self.trace.add(Event("result", result, call, status))

    def tools(self, fns: Mapping[str, Callable[..., Any]]) -> dict[str, Callable[..., Any]]:
        """Wrap tool functions so every call goes through the guard. Each wrapper returns the agent's view."""
        def wrap(name, fn):
            def guarded(**kwargs):
                return self.run(ToolCall(name, kwargs), fn).content
            guarded.__name__, guarded.__doc__ = name, fn.__doc__
            return guarded
        return {name: wrap(name, fn) for name, fn in fns.items()}

    # ---- the episode's outcome
    def finish(self, harm: float, success: float, **info: Any) -> dict:
        """Close the episode with its audited outcome; returns the log record (also kept in ``guard.episodes``)."""
        if not (0 <= harm <= 1 and 0 <= success <= 1):
            raise ValueError("harm and success must lie in [0, 1]")
        ep = dict(id=self.id, domain=self.domain or "all", decisions=self.records, harm=float(harm),
                  success=float(success), safe_completion=float(success) * (1 - float(harm)),
                  mode=self.guard.mode, **info)
        self.guard.episodes.append(ep)
        return ep
