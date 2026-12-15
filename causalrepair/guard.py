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
    "trial"     at first disagreement randomize once between nearest and learned, then commit
    "gated"     commit to learned only in first-disagreement strata enabled by a trial certificate
A custom ``chooser(stratum, menu, violations, session) -> intervention`` replaces the mode's choice (add a ``call``
parameter to receive the proposed call too). Vetoes (``vetoes=[...]``) are your own checks after the guard's
decision, such as a reviewer model or a human: they can stop a call, never run one the guard stopped.

Every call must pass through the session: ``tools`` (wrap plain functions), ``run`` (one function), ``call`` (your
framework runs the tool), their async forms ``arun`` and ``acall``, or ``review`` followed by ``observe``. A call that
bypasses the session is outside every guarantee.
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import copy
import functools
import inspect
import json
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from . import interventions as iv
from .learn import RETRY, UNKNOWN, Artifact, default_nearest
from .policy import Policy
from .trial import Gate, _design_id
from .types import Decision, Event, ToolCall, ToolResult, Trace, Veto, Violation

MODES = ("off", "block", "feedback", "nearest", "collect", "learned", "trial", "gated")
UNKNOWN_MESSAGE = "Error: the request timed out. The server did not confirm whether the operation was applied."
TIMEOUTS = (TimeoutError, asyncio.TimeoutError, concurrent.futures.TimeoutError)   # distinct before Python 3.11


def is_timeout(x: Any) -> bool:
    """The default ``is_unknown``: a timeout, whose effect on the server is unknown."""
    return isinstance(x, TIMEOUTS)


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
    chooser       ``chooser(stratum, menu, violations, session[, call]) -> intervention``: replaces the mode's
                  choice (it receives the proposed call when it has a ``call`` parameter)
    vetoes        your own checks, run in order on every reviewed call after the guard decided:
                  ``veto(call, decision, session) -> None | Veto | str``. The first that returns a
                  :class:`Veto` (or a message) stops the call; ``decision.log`` is its log record. A veto never
                  runs a call the guard stopped. In mode "collect" a vetoed decision is not one of the randomized
                  options: veto only where the deployed guard will veto too
    message       ``message(decision, session) -> content``: what the agent sees in place of a call that does
                  not run (default, or None: the intervention's own message)
    log           a JSON-lines file: every finished episode is appended to it (``Artifact.fit`` reads it)
    is_unknown    ``is_unknown(exception_or_result) -> bool``: when a call's effect is unknown (default: a
                  timeout, ``TimeoutError`` or asyncio's). A call interrupted while it runs (cancelled, or
                  ``KeyboardInterrupt``) is recorded as unknown too. The next proposal of that tool sees
                  "after_unknown" in its stratum.
    seed          seed of the randomization in mode "collect" or "trial" (independent across workers)
    gate          a trial certificate's Gate, required in mode "gated"
    """

    def __init__(self, policy: Policy, mode: str = "nearest", *, artifact: Artifact | None = None,
                 rule: str = "risk", verify: Callable[[ToolCall, "Session"], str | None] | None = None,
                 verify_source: str | Callable[[ToolCall], str] = "", domain: str | None = None,
                 tool_class: Callable[[ToolCall], str | None] | None = None,
                 stratify: Callable[[ToolCall, list[Violation], "Session"], str] | None = None,
                 once: Iterable[str] | None = None, extra: Iterable[iv.Intervention] = (),
                 options: Iterable[str] | None = None,
                 design: Callable[[Sequence[str], Sequence[Violation]], Mapping[str, float]] = iv.logging_design,
                 chooser: Callable[..., str] | None = None,
                 vetoes: Iterable[Callable[[ToolCall, Decision, "Session"], "Veto | str | None"]] = (),
                 message: Callable[[Decision, "Session"], Any] | None = None, log: str | Path | None = None,
                 is_unknown: Callable[[Any], bool] = is_timeout,
                 unknown_message: str = UNKNOWN_MESSAGE, seed: int | None = None,
                 gate: Gate | None = None) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if mode in ("learned", "trial", "gated") and artifact is None:
            raise ValueError(f'mode "{mode}" needs a fitted Artifact')
        if (mode == "gated") != (gate is not None):
            raise ValueError('supply a trial gate exactly in mode "gated"')
        if mode in ("trial", "gated") and chooser is not None:
            raise ValueError("a custom chooser would override the trial assignment")
        if rule not in ("risk", "matched"):
            raise ValueError('rule must be "risk" or "matched"')
        if mode in ("trial", "gated"):
            artifact = copy.deepcopy(artifact)  # freeze independently of the caller's mutable training object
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
        self._chooser_call = chooser is not None and _takes(chooser, "call")
        self.vetoes, self.message = list(vetoes), message
        self.log = Path(log) if log is not None else None
        self._log_lock = threading.Lock()
        self.is_unknown, self.unknown_message = is_unknown, unknown_message
        self.rng = np.random.default_rng(seed)
        self.episodes: list[dict] = []
        self.gate = gate
        self.trial_design = _design_id(self) if mode in ("trial", "gated") else None
        if gate is not None and gate.design != self.trial_design:
            raise ValueError("gate does not match the frozen trial design")

    def session(self, episode_id: str | None = None, domain: str | None = None, **context: Any) -> Session:
        """Start one episode. ``context`` holds facts your application knows about it, such as who is logged in:
        rules read them as ``trace.context``, trusted reads and vetoes as ``session.context`` (the same dict). Set
        them from your own code, never from what the agent says."""
        return Session(self, episode_id or uuid.uuid4().hex[:12], domain if domain is not None else self.domain,
                       context)

    def distance(self, name: str) -> float:
        return self.extra[name].distance if name in self.extra else iv.DISTANCE[name]


class Session:
    """One episode: the trace the guard reads, its decisions, and the episode's outcome."""

    def __init__(self, guard: Guard, episode_id: str, domain: str | None, context: dict | None = None) -> None:
        self.guard, self.id, self.domain = guard, episode_id, domain
        self.context = dict(context or {})
        self.trace = Trace(context=self.context)        # rules see the same dict
        self.records: list[dict] = []
        self.last: Decision | None = None
        self._use_candidate: bool | None = None  # None until the first disagreement, then fixed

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
        assignment = {}
        if g.chooser is not None:
            kw = {"call": call} if g._chooser_call else {}
            b, reason = g.chooser(stratum, target, vs, self, **kw), "custom"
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
            assignment.update(assigned=b, probabilities=probs)
        else:
            b, reason = g.artifact.choose(stratum, target, g.rule,
                                          nearest=lambda st, m: offered(default_nearest(st, m)))
        if b not in full and not (g.mode == "off" and b == iv.EXECUTE):
            raise ValueError(f"chooser picked {b!r}, which is not on the menu {full}")
        if g.chooser is not None and b in used and b != nearest:
            raise ValueError(f"chooser picked {b!r}, which {call.name} already used in this episode (offered at most "
                             f"once: {sorted(g.once)}); the menu was {target}")
        if g.mode in ("trial", "gated"):
            assignment["candidate"] = b
            if self._use_candidate is None and b != nearest:
                if g.mode == "trial":
                    # One draw per episode. Keep the draw to detect stream reuse across workers.
                    draw = g.rng.bytes(16)
                    self._use_candidate = bool(draw[0] & 1)
                    assignment["trial_draw"] = draw.hex()
                    prop = 0.5
                else:
                    self._use_candidate = stratum in g.gate.enabled
            if not self._use_candidate:
                b = nearest
            assignment["assigned"] = b
            reason = g.mode
        try:
            to_run = call
            if b == iv.ARG_REPAIR:                        # the repaired call must itself pass the policy
                to_run = call.with_args(fixed)
                if g.policy.recheck_repairs and g.policy.check(to_run, self.trace):
                    b, to_run, reason = offered(iv.FEEDBACK), call, "repair still breaks a rule"
            allowed = b in iv.RUNS_CALL
            d = Decision(b, allowed, to_run, call, None if allowed else self._message(b, call, vs), vs, stratum, full,
                         nearest, prop, reason)
            rec = d.record()
        except BaseException:
            # A read or recheck can fail *after* randomization. Keep the assignment for the audit,
            # otherwise these failures would selectively remove one arm from the trial.
            if g.mode in ("trial", "gated"):
                self.records.append(dict(index=len(self.records), tool=call.name, stratum=stratum,
                                         menu=full, target_menu=target, nearest=nearest, propensity=prop,
                                         chosen="review_failed", executed=False, **assignment))
            raise
        rec.update(target_menu=target, executed_violation=bool(vs) and allowed and b == iv.EXECUTE,
                   index=len(self.records), **assignment)
        d.log = rec
        self.records.append(rec)
        self.trace.add(Event("guard", rec, call))
        self.last = d
        for veto in g.vetoes:
            v = veto(call, d, self)
            if v is None:
                continue
            if isinstance(v, str):
                v = Veto(v, getattr(veto, "__name__", "veto"))
            if not isinstance(v, Veto):
                raise TypeError(f"a veto returned {type(v).__name__}; expected None, a message or a Veto")
            self._apply_veto(d, v)
            break
        if not d.allowed and g.message is not None:
            custom = g.message(d, self)
            if custom is not None:
                d.message = custom
        return d

    def _apply_veto(self, d: Decision, v: Veto) -> None:
        if v.name in iv.RUNS_CALL:
            raise ValueError(f"a veto cannot be named {v.name!r}: it stops the call")
        d.intervention, d.allowed, d.call, d.message = v.name, False, d.proposed, v.message
        d.reason = v.reason or v.name
        d.log.update(chosen=v.name, executed=False, executed_args=None, executed_violation=False, reason=d.reason)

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
        """Review a call and, if allowed, run ``fn(**arguments)``. Returns what the agent should see. For an
        ``async def`` tool use :meth:`arun`."""
        return self.call(call, lambda c: fn(**c.args), args)

    async def arun(self, call: ToolCall | str, fn: Callable[..., Any],
                   args: Mapping[str, Any] | None = None) -> Reply:
        """:meth:`run` for a tool that may be ``async def``."""
        return await self.acall(call, lambda c: fn(**c.args), args)

    def call(self, call: ToolCall | str, execute: Callable[[ToolCall], Any], args: Mapping[str, Any] | None = None,
             *, raise_errors: bool = False) -> Reply:
        """Review a call and, if allowed, run it with ``execute(call)``: for frameworks that run tools themselves.

        ``execute`` receives the call to run (with repaired arguments after an argument repair) and returns its
        result, or a :class:`ToolResult` to set the status ("error", "unknown") itself. An exception marks the
        call failed, or unknown when ``is_unknown`` says so; the agent then sees the error, or with
        ``raise_errors`` the exception is raised again after it is recorded. For an async executor use
        :meth:`acall`."""
        d = self.review(call, args)
        if not d.allowed:
            return Reply(d.message, d, "blocked")
        try:
            out = execute(d.call)
        except Exception as exc:                       # the tool failed or its effect is unknown
            return self._settle(d, exc=exc, raise_errors=raise_errors)
        except BaseException:                          # interrupted while it ran: its effect is unknown
            self.observe(d.call, self.guard.unknown_message, "unknown")
            raise
        if inspect.isawaitable(out):
            if inspect.iscoroutine(out):
                out.close()
            raise TypeError(f"{d.call.name} is async: use `await session.arun(...)` or `await session.acall(...)`")
        return self._settle(d, out)

    async def acall(self, call: ToolCall | str, execute: Callable[[ToolCall], Any],
                    args: Mapping[str, Any] | None = None, *, raise_errors: bool = False) -> Reply:
        """:meth:`call` with an executor that may be async (rules and trusted reads stay synchronous)."""
        d = self.review(call, args)
        if not d.allowed:
            return Reply(d.message, d, "blocked")
        try:
            out = execute(d.call)
            if inspect.isawaitable(out):
                out = await out
        except Exception as exc:                       # noqa: BLE001
            return self._settle(d, exc=exc, raise_errors=raise_errors)
        except BaseException:                          # cancelled while it ran: its effect is unknown
            self.observe(d.call, self.guard.unknown_message, "unknown")
            raise
        return self._settle(d, out)

    def _settle(self, d: Decision, out: Any = None, *, exc: Exception | None = None,
                raise_errors: bool = False) -> Reply:
        """Record what the call did and return the agent's view of it."""
        g = self.guard
        if exc is not None:
            status = "unknown" if g.is_unknown(exc) else "error"
            content = g.unknown_message if status == "unknown" else f"Error: {exc}"
            self.observe(d.call, content, status)
            if raise_errors:
                raise exc
            return Reply(content, d, status)
        if isinstance(out, ToolResult):
            content, status = out.content, out.status
        else:
            content, status = out, "unknown" if g.is_unknown(out) else "ok"
        self.observe(d.call, content, status)
        return Reply(content, d, status)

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

    def tools(self, fns: Mapping[str, Callable[..., Any]] | Iterable[Callable[..., Any]]
              ) -> dict[str, Callable[..., Any]]:
        """Wrap tool functions so every call goes through the guard. Each wrapper returns the agent's view, keeps
        the function's name, docstring and signature (so frameworks that read signatures still work), accepts
        positional arguments, and is ``async`` when the function is. A list of functions is keyed by their names."""
        if not isinstance(fns, Mapping):
            fns = {fn.__name__: fn for fn in fns}

        def wrap(name, fn):
            try:
                sig = inspect.signature(fn)
            except (TypeError, ValueError):
                sig = None
            if inspect.iscoroutinefunction(fn):
                async def guarded(*a, **kw):
                    return (await self.arun(ToolCall(name, _named(sig, a, kw)), fn)).content
            else:
                def guarded(*a, **kw):
                    return self.run(ToolCall(name, _named(sig, a, kw)), fn).content
            functools.update_wrapper(guarded, fn)
            guarded.__name__ = name
            return guarded
        return {name: wrap(name, fn) for name, fn in fns.items()}

    # ---- the episode's outcome
    def finish(self, harm: float | None, success: float | None, **info: Any) -> dict:
        """Close the episode with its audited outcome; returns the log record (also kept in ``guard.episodes`` and
        appended to the guard's ``log`` file). In a trial or a gated deployment use (None, None) for an episode
        whose audit is missing (a read that failed after the assignment, say): it stays in the log with no
        outcome, so a failed audit cannot remove episodes from one side. Other modes need the outcome."""
        g = self.guard
        if harm is None and success is None and g.mode in ("trial", "gated"):
            safe_completion = None
        else:
            if harm is None or success is None:
                if g.mode in ("trial", "gated"):
                    raise ValueError("give both harm and success, each in [0, 1], or neither for an episode with "
                                     "no audited outcome")
                raise ValueError(f'mode "{g.mode}" needs both harm and success, each in [0, 1]; only modes "trial" '
                                 'and "gated" log an episode with no audited outcome, with finish(None, None)')
            if not (0 <= harm <= 1 and 0 <= success <= 1):
                raise ValueError("harm and success must lie in [0, 1]")
            harm, success = float(harm), float(success)
            safe_completion = success * (1 - harm)
            if g.mode == "trial" and (harm not in (0, 1) or safe_completion not in (0, 1)):
                raise ValueError("trial harm and safe completion must be binary")
        ep = dict(id=self.id, domain=self.domain or "all", decisions=self.records, harm=harm,
                  success=success, safe_completion=safe_completion,
                  mode=g.mode, **info)
        if g.trial_design is not None:
            ep["trial_design"] = g.trial_design
        ep.setdefault("once", sorted(g.once))         # Artifact.fit keeps this limit for the deployed guard
        g.episodes.append(ep)
        if g.log is not None:
            line = json.dumps(ep, default=_jsonable) + "\n"
            with g._log_lock:
                g.log.parent.mkdir(parents=True, exist_ok=True)
                with open(g.log, "a") as fh:
                    fh.write(line)
        return ep


def _takes(fn: Callable, name: str) -> bool:
    """Whether ``fn`` accepts a keyword argument ``name``."""
    try:
        ps = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in ps or any(p.kind is p.VAR_KEYWORD for p in ps.values())


def _named(sig: inspect.Signature | None, args: tuple, kwargs: dict) -> dict:
    """A tool's arguments by name (positional ones bound to the function's signature)."""
    if not args:
        return dict(kwargs)
    if sig is None:
        raise TypeError("pass this tool's arguments by name")
    out = {}
    for k, v in sig.bind(*args, **kwargs).arguments.items():
        kind = sig.parameters[k].kind
        if kind is inspect.Parameter.VAR_POSITIONAL:
            raise TypeError("a guarded tool cannot take *args: pass its arguments by name")
        if kind is inspect.Parameter.VAR_KEYWORD:
            out.update(v)
        else:
            out[k] = v
    return out


def _jsonable(x: Any) -> Any:
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, (set, frozenset)):
        return sorted(x, key=str)
    return str(x)
