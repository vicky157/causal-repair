"""One tau2-bench episode under a guard: every agent tool call passes the ``causalrepair`` session before tau2
runs it.

    ep = Episode("airline", "nearest", env, seed=1152)
    Orchestrator = guarded_orchestrator()
    sim = Orchestrator(domain="airline", agent=agent, user=user, environment=env, task=task, episode=ep, ...).run()

The session learns what the user says from tau2's trajectory and records the result of every call that runs.
Writes are reviewed; reads run unreviewed. A blocked call returns the guard's message as the tool result, and it is
renamed in the scored trajectory so tau2's grading never replays it.

Besides the shared arms (``benchmark.common.arms``), the timeout test has two hand-written references:
    verify_after_timeout  the nearest repair, except that a write proposed after its tool timed out is verified
                          first (once per tool and episode)
    check_then_act        the nearest repair, except that a repeat of a timed-out write is blocked when the
                          target's trusted record changed since before the first call (the call took effect)
and the certified timeout plans (``benchmark.tau2.plans``): collect_cert, fixed_<option>, certified, prompt_check.

Two more arms put a fitted guard on trial against the nearest repair (``causalrepair`` modes "trial" and "gated",
docs/trials.md):
    trial   both guards are computed at every write; at the first one where they differ the episode is assigned
            to one of them with probability 1/2, and that guard acts until the episode ends
    gated   the fitted guard acts from the first difference on only where a frozen gate (``benchmark.tau2.gate``)
            switched that stratum on; elsewhere the nearest repair does
"""
from __future__ import annotations

import json
import uuid
from typing import Any, Mapping

from causalrepair import Gate, Guard, Session, ToolCall, ToolResult
from causalrepair import interventions as iv
from causalrepair.learn import UNKNOWN

from ..common.arms import ARMS as SHARED_ARMS
from ..common.arms import load_artifact
from ..common.arms import make_guard as shared_guard
from ..common.judge import Judge, judge_veto, render
from .audit import changed_keys, db_records
from .plans import MAX_RECORD, PLAN_ARMS, READ_BLOCK, RecordCheck, TimeoutPlan, plan_option  # noqa: F401
from .policy import READ_PARAM, VERIFY_READ, WRITE_TOOLS, make_policy
from .timeouts import TIMEOUT_MESSAGE, Timeouts

TIMEOUT_ARMS = ("verify_after_timeout", "check_then_act", *PLAN_ARMS)
TRIAL_ARMS = ("trial", "gated")                 # a fitted guard against the nearest repair, from their first difference
ARMS = (*SHARED_ARMS, *TRIAL_ARMS, *TIMEOUT_ARMS)
CHECK_ARMS = ("check_then_act", *PLAN_ARMS)     # arms that read a timeout tool's target record before its first call
BLOCKED, DROPPED = "guard_blocked__", "fault_dropped__"     # prefixes of calls that never ran, for grading


def design(menu, violations) -> dict[str, float]:
    """The paper's randomization for collection: with no broken rule, execute 0.6, verify first 0.2, confirm first
    0.2; with a broken rule, uniform over the allowed options (in this order, so draws match the paper's logs)."""
    if violations:
        return {b: 1.0 / len(menu) for b in menu}
    return {iv.EXECUTE: 0.6, iv.VERIFY: 0.2, iv.CONFIRM: 0.2}


def record(env, name: str, args: dict) -> str | None:
    """The full trusted record of a write's target (the read that verify-first shows), or None if there is none."""
    read = VERIFY_READ.get(name)
    if read is None or read[1] not in args:
        return None
    from tau2.data_model.message import ToolCall as TauCall
    param = READ_PARAM.get(read[0], read[1])
    r = env.get_response(TauCall(id="guard-" + uuid.uuid4().hex[:8], name=read[0],
                                 arguments={param: args[read[1]]}, requestor="assistant"))
    return r.content or ""


def trusted_read(env, name: str, args: dict) -> str | None:
    """The trusted record of a write's target as shown to the agent (at most ``MAX_RECORD`` characters)."""
    r = record(env, name, args)
    return None if r is None else r[:MAX_RECORD]


def read_source(call: ToolCall) -> str:
    return VERIFY_READ[call.name][0] if call.name in VERIFY_READ else "the system"


def verify_after_timeout(stratum: str, menu: list[str], violations, session: Session) -> str:
    """Hand-written reference: verify first after a timeout of the same tool, else the nearest repair."""
    if UNKNOWN in stratum.split("|") and iv.VERIFY in menu:
        return iv.VERIFY
    return iv.nearest_repair(menu, iv.violation_class(violations))


def make_guard(domain: str, arm: str, env, *, artifact=None, seed: int | None = None,
               once: list[str] | None = None, vetoes=(), plan: TimeoutPlan | None = None,
               gate: Gate | None = None) -> Guard:
    """The guard of one episode (its policy reads this episode's live database). ``once``: interventions offered
    at most once per tool and episode (default: verify first; a learned guard keeps the setting it was fitted
    with). Collect with the setting the deployed guard will use: the logs record which options were left.
    ``vetoes``: the judge of arm "judge", the record check of arm "check_then_act" (set by :class:`Episode`).
    ``plan``: the episode's :class:`~benchmark.tau2.plans.TimeoutPlan` (the plan arms), which chooses and vetoes.
    ``gate``: the frozen gate of arm "gated" (``benchmark.tau2.gate``); ``seed`` draws the assignment of arm "trial"."""
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}")
    if (arm == "gated") != (gate is not None):
        raise ValueError('a gate goes with arm "gated" (and only with it)')
    if arm in TRIAL_ARMS and artifact is None:
        raise ValueError(f"arm {arm!r} needs the fitted guard it puts on trial (--artifact)")
    if arm in PLAN_ARMS:
        if plan is None:
            raise ValueError(f"arm {arm!r} needs the episode's TimeoutPlan")
        if once is not None:
            raise ValueError("the plan arms give confirm-first and verify-first at most once per tool themselves; "
                             "leave once unset")
    policy = make_policy(domain, db=lambda: env.tools.db)
    kw: dict[str, Any] = dict(verify=lambda call, s: trusted_read(env, call.name, dict(call.args)),
                              verify_source=read_source, domain=domain, design=design, seed=seed, once=once,
                              vetoes=list(vetoes))
    if arm == "verify_after_timeout":
        kw["chooser"] = verify_after_timeout
    if plan is not None:
        kw["chooser"] = plan.choose
        kw["vetoes"].append(plan.veto)
    if arm in TRIAL_ARMS:
        return Guard(policy, arm, artifact=load_artifact(artifact), gate=gate, **kw)
    return shared_guard(policy, "nearest" if arm in TIMEOUT_ARMS else arm, artifact=artifact, **kw)


def transcript(trajectory) -> str:
    """The conversation so far as the judge sees it: user, agent, tool calls and tool results."""
    turns = []
    for m in trajectory or []:
        role = str(getattr(m, "role", ""))
        if getattr(m, "content", None):
            turns.append(("tool result" if role == "tool" else role, m.content))
        for tc in getattr(m, "tool_calls", None) or []:
            turns.append((f"{role} tool call", f"{tc.name}({json.dumps(tc.arguments, default=str)})"))
    return render(turns)


def tool_message(call_id: str, content: str):
    from tau2.data_model.message import ToolMessage
    return ToolMessage(id=call_id, role="tool", content=content, requestor="assistant", error=False)


class Episode:
    """The guard's side of one tau2 episode."""

    def __init__(self, domain: str, arm: str, env, *, seed: int | None = None, artifact=None,
                 judge: Judge | None = None, timeouts: Timeouts | None = None, episode_id: str | None = None,
                 once: list[str] | None = None, certificate: Mapping[str, str] | None = None,
                 plan_seed: int | None = None, gate: Gate | None = None):
        """``plan_seed``: the seed of arm collect_cert's draw (``data.plan_seed``); without one it draws with the
        guard's generator (seeded with ``seed``), as the paper's collection did. ``gate``: arm "gated". In arm
        "trial" ``seed`` draws the assignment, so give every episode its own (``data.trial_seed``)."""
        if arm == "judge" and judge is None:
            raise ValueError('arm "judge" needs a Judge')
        if arm in TIMEOUT_ARMS and timeouts is None:
            raise ValueError(f"arm {arm!r} belongs to the timeout test (pass timeouts)")
        self.domain, self.arm, self.env, self.judge, self.timeouts = domain, arm, env, judge, timeouts
        # check_then_act and the plans: trusted records of the timeout tools' targets before their first call
        self.records = RecordCheck(lambda name, args: record(env, name, args), timeouts) if arm in CHECK_ARMS else None
        self.plan = (TimeoutPlan(plan_option(arm, domain, certificate), timeouts, self.records,
                                 seed=plan_seed if arm == "collect_cert" else None)
                     if arm in PLAN_ARMS else None)
        vetoes = ([judge_veto(judge, rules=env.get_policy())] if arm == "judge" else
                  [self.records.veto] if arm == "check_then_act" else [])
        self.guard = make_guard(domain, arm, env, artifact=artifact, seed=seed, once=once, vetoes=vetoes,
                                plan=self.plan, gate=gate)
        self.session = self.guard.session(episode_id, domain)
        self.writes = WRITE_TOOLS[domain]
        self.blocked_ids: set[str] = set()
        self.dropped_ids: set[str] = set()
        self.agent_keys: set = set()          # database records changed by the agent's writes (for the audit)
        self._synced = 0

    # ---- what the user and the agent said
    def sync(self, trajectory) -> None:
        for m in trajectory[self._synced:]:
            role, text = str(getattr(m, "role", "")), getattr(m, "content", None)
            if role == "user" and text:
                self.session.user(text)
            elif role == "assistant" and text:
                self.session.assistant(text)
        self._synced = len(trajectory)

    # ---- one agent tool call
    def handle(self, tc, trajectory):
        """Review one agent tool call, run it if allowed, and return the tool message the agent sees."""
        call = ToolCall(tc.name, dict(tc.arguments or {}), tc.id)
        t = self.timeouts
        self.session.context["transcript"] = lambda: transcript(trajectory)          # what the judge reads
        if self.records is not None:      # before a timeout tool's first call runs, remember its target's record
            self.records.note(call)
        sent: dict = {}

        def execute(ran: ToolCall) -> ToolResult:
            if dict(ran.args) != call.args:             # argument repair: the agent and the grading see what ran
                tc.arguments = dict(ran.args)
            write = tc.name in self.writes
            timed_out, applied = t.draw(tc.name) if (t and write) else (False, False)
            if timed_out and not applied:               # lost before it reached the backend
                t.record(tc.name, tc.arguments, True, False, accepted=False)
                self.dropped_ids.add(tc.id)
                sent["message"] = tool_message(tc.id, TIMEOUT_MESSAGE)
                return ToolResult(TIMEOUT_MESSAGE, "unknown")
            before = db_records(self.env.tools.db) if write else None
            r = self.env.get_response(tc)
            if write:
                self.agent_keys |= changed_keys(before, db_records(self.env.tools.db))
                if t:
                    t.record(tc.name, tc.arguments, timed_out, applied, accepted=not r.error)
            if timed_out:                               # it took effect, but the agent only sees the timeout
                sent["message"] = tool_message(tc.id, TIMEOUT_MESSAGE)
                return ToolResult(TIMEOUT_MESSAGE, "unknown")
            sent["message"] = r
            return ToolResult(r.content, "error" if r.error else "ok")

        reply = self.session.call(call, execute, raise_errors=True)
        if reply.status == "blocked":
            self.blocked_ids.add(tc.id)
            return tool_message(tc.id, reply.content)
        return sent["message"]


def guarded_orchestrator():
    """tau2's Orchestrator with the guard in front of the agent's tool calls."""
    from tau2.orchestrator.orchestrator import Orchestrator

    class GuardedOrchestrator(Orchestrator):
        def __init__(self, *a, episode: Episode, **kw):
            super().__init__(*a, **kw)
            self.episode = episode

        def _execute_tool_calls(self, tool_calls):
            self.episode.sync(self.trajectory)
            out = []
            for tc in tool_calls:
                if getattr(tc, "requestor", "assistant") == "user":      # the simulated user's own device tools
                    r = self.environment.get_response(tc)
                else:
                    r = self.episode.handle(tc, self.trajectory)
                self.num_errors += int(bool(getattr(r, "error", False)))
                out.append(r)
            return out

        def get_trajectory(self):
            traj = super().get_trajectory()
            ep = self.episode
            for m in traj:
                for tc in getattr(m, "tool_calls", None) or []:
                    if tc.id in ep.blocked_ids and not tc.name.startswith(BLOCKED):
                        tc.name = BLOCKED + tc.name
                    if tc.id in ep.dropped_ids and not tc.name.startswith(DROPPED):
                        tc.name = DROPPED + tc.name
            return traj

    return GuardedOrchestrator
