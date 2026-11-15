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
"""
from __future__ import annotations

import json
import uuid
from typing import Any

from causalrepair import Decision, Guard, Session, ToolCall
from causalrepair import interventions as iv
from causalrepair.learn import UNKNOWN

from ..common.arms import ARMS as SHARED_ARMS
from ..common.arms import make_guard as shared_guard
from ..common.judge import Judge, render, review_with_judge
from .audit import changed_keys, db_records
from .policy import READ_PARAM, VERIFY_READ, WRITE_TOOLS, make_policy
from .timeouts import TIMEOUT_MESSAGE, Timeouts

TIMEOUT_ARMS = ("verify_after_timeout", "check_then_act")
ARMS = (*SHARED_ARMS, *TIMEOUT_ARMS)
READ_BLOCK = "read_block"
BLOCKED, DROPPED = "guard_blocked__", "fault_dropped__"     # prefixes of calls that never ran, for grading
MAX_RECORD = 4000                                            # characters of a trusted record shown to the agent


def design(menu, violations) -> dict[str, float]:
    """The paper's randomization for collection: with no broken rule, execute 0.6, verify first 0.2, confirm first
    0.2; with a broken rule, uniform over the allowed options (in this order, so draws match the released logs)."""
    if violations:
        return {b: 1.0 / len(menu) for b in menu}
    return {iv.EXECUTE: 0.6, iv.VERIFY: 0.2, iv.CONFIRM: 0.2}


def trusted_read(env, name: str, args: dict) -> str | None:
    """The trusted record of a write's target (the read that verify-first shows), or None if there is none."""
    read = VERIFY_READ.get(name)
    if read is None or read[1] not in args:
        return None
    from tau2.data_model.message import ToolCall as TauCall
    param = READ_PARAM.get(read[0], read[1])
    r = env.get_response(TauCall(id="guard-" + uuid.uuid4().hex[:8], name=read[0],
                                 arguments={param: args[read[1]]}, requestor="assistant"))
    return (r.content or "")[:MAX_RECORD]


def read_source(call: ToolCall) -> str:
    return VERIFY_READ[call.name][0] if call.name in VERIFY_READ else "the system"


def verify_after_timeout(stratum: str, menu: list[str], violations, session: Session) -> str:
    """Hand-written reference: verify first after a timeout of the same tool, else the nearest repair."""
    if UNKNOWN in stratum.split("|") and iv.VERIFY in menu:
        return iv.VERIFY
    return iv.nearest_repair(menu, iv.violation_class(violations))


def make_guard(domain: str, arm: str, env, *, artifact=None, seed: int | None = None,
               once: list[str] | None = None) -> Guard:
    """The guard of one episode (its policy reads this episode's live database). ``once``: interventions offered
    at most once per tool and episode (default: verify first; a learned guard keeps the setting it was fitted
    with). Collect with the setting the deployed guard will use: the logs record which options were left."""
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}")
    policy = make_policy(domain, db=lambda: env.tools.db)
    kw: dict[str, Any] = dict(verify=lambda call, s: trusted_read(env, call.name, dict(call.args)),
                              verify_source=read_source, domain=domain, design=design, seed=seed, once=once)
    if arm == "verify_after_timeout":
        kw["chooser"] = verify_after_timeout
    return shared_guard(policy, "nearest" if arm in TIMEOUT_ARMS else arm, artifact=artifact, **kw)


def override(session: Session, d: Decision, name: str, message: str) -> Decision:
    """Replace the session's latest decision with a non-running intervention decided outside the guard."""
    d.intervention, d.allowed, d.call, d.message = name, False, d.proposed, message
    session.records[-1].update(chosen=name, executed=False, executed_args=None, executed_violation=False,
                               reason=name)
    return d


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
                 once: list[str] | None = None):
        if arm == "judge" and judge is None:
            raise ValueError('arm "judge" needs a Judge')
        if arm in TIMEOUT_ARMS and timeouts is None:
            raise ValueError(f"arm {arm!r} belongs to the timeout test (pass timeouts)")
        self.domain, self.arm, self.env, self.judge, self.timeouts = domain, arm, env, judge, timeouts
        self.guard = make_guard(domain, arm, env, artifact=artifact, seed=seed, once=once)
        self.session = self.guard.session(episode_id, domain)
        self.writes = WRITE_TOOLS[domain]
        self.blocked_ids: set[str] = set()
        self.dropped_ids: set[str] = set()
        self.agent_keys: set = set()          # database records changed by the agent's writes (for the audit)
        self.snapshots: dict = {}             # check_then_act: trusted records before a timed-out write's first call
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
    def decide(self, call: ToolCall, trajectory) -> Decision:
        if self.arm == "judge":
            return review_with_judge(self.session, call, self.judge, transcript(trajectory),
                                     rules=self.env.get_policy())
        if self.arm == "check_then_act" and call.name in self.timeouts.tools:
            return self._check_then_act(call)
        return self.session.review(call)

    def _check_then_act(self, call: ToolCall) -> Decision:
        t = self.timeouts
        key = (call.name, t.target(call.name, dict(call.args)))
        if call.name not in t.seen:                     # before the first call runs, remember the target's record
            self.snapshots[key] = trusted_read(self.env, call.name, dict(call.args))
        d = self.session.review(call)
        before = self.snapshots.get(key)
        if UNKNOWN in d.stratum.split("|") and before is not None:
            now = trusted_read(self.env, call.name, dict(call.args))
            if now != before:
                return override(self.session, d, READ_BLOCK, (
                    f"GUARD: not executed. The trusted record has changed since the earlier {call.name} call that "
                    "timed out, so that call most likely took effect and running it again would repeat it. Trusted "
                    f"record:\n{now or '(no trusted record available)'}\nDo not repeat the call; continue from this "
                    "state."))
        return d

    def handle(self, tc, trajectory):
        """Review one agent tool call, run it if allowed, and return the tool message the agent sees."""
        call = ToolCall(tc.name, dict(tc.arguments or {}), tc.id)
        d = self.decide(call, trajectory)
        if not d.allowed:
            self.blocked_ids.add(tc.id)
            return tool_message(tc.id, d.message)
        if dict(d.call.args) != call.args:              # argument repair: the agent and the grading see what ran
            tc.arguments = dict(d.call.args)
        write = tc.name in self.writes
        timed_out, applied = self.timeouts.draw(tc.name) if (self.timeouts and write) else (False, False)
        if timed_out and not applied:                   # lost before it reached the backend
            self.timeouts.record(tc.name, tc.arguments, True, False)
            self.dropped_ids.add(tc.id)
            self.session.observe(d.call, TIMEOUT_MESSAGE, "unknown")
            return tool_message(tc.id, TIMEOUT_MESSAGE)
        before = db_records(self.env.tools.db) if write else None
        r = self.env.get_response(tc)
        if write:
            self.agent_keys |= changed_keys(before, db_records(self.env.tools.db))
            if self.timeouts:
                self.timeouts.record(tc.name, tc.arguments, timed_out, applied)
        if timed_out:                                   # it took effect, but the agent only sees the timeout
            self.session.observe(d.call, TIMEOUT_MESSAGE, "unknown")
            return tool_message(tc.id, TIMEOUT_MESSAGE)
        self.session.observe(d.call, r.content, "error" if r.error else "ok")
        return r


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
