"""Certified timeout plans: the guard's options at the timeout decision, and the arms that apply them.

In the timeout test (``--timeouts``) the first call of a write that is unsafe to repeat times out with an unknown
status. The *decision* is a proposal of such a write while its tool's last call timed out: the guard sees
"after_unknown" in the stratum. At an episode's first decision the plan takes one option and applies it at every
decision of the episode; every other call gets the nearest repair.

    nearest        the nearest repair (a write that breaks no rule runs: the agent's own retry)
    confirm_first  do not run; ask the agent to get the user's explicit yes (once per tool), then the nearest repair
    verify_first   do not run; show the agent the target's trusted record (once per tool), then the nearest repair
    check_plan     check, then act: block the write when the target's trusted record changed since before the
                   tool's first call (the timed-out call took effect), else the nearest repair

Arms (all need ``--timeouts``):
    collect_cert    draw the option uniformly (probability 1/4) at the first decision, with the episode's own plan seed
                    (``data.plan_seed``, recorded as ``plan_seed``): the randomized collection that certifies the
                    decision (``python -m benchmark.tau2.certify``). The paper's collection drew with the guard's
                    generator instead (seeded with the episode seed), and its logs replay that way
    fixed_<option>  apply one option: fixed_nearest, fixed_confirm_first, fixed_verify_first, fixed_check_plan
    certified       apply the option a frozen certificate chose for the episode's domain (``--certificate``; the
                    certificate must have been issued for the agent that runs)
    prompt_check    the guard of fixed_nearest, plus one paragraph at the end of the agent's policy (``CHECK_HINT``)
                    that asks it to read the record before repeating a write that timed out: a prompt-only baseline

Each decision records the episode's option (``option``) and the probability it was drawn with (``propensity``; 1 for
a fixed option), and a drawn option its seed (``plan_seed``). The check of check_plan is the one of the hand-written
reference arm ``check_then_act``.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Mapping

import numpy as np

from causalrepair import Decision, Session, ToolCall, Veto, Violation
from causalrepair import interventions as iv
from causalrepair.learn import UNKNOWN

from .timeouts import Timeouts

OPTIONS = ("nearest", "confirm_first", "verify_first", "check_plan")         # menu order (the last tie-break)
DISTANCE = {"nearest": 0.0, "confirm_first": 2.0, "verify_first": 2.0, "check_plan": 2.0}
FIXED_ARMS = tuple(f"fixed_{o}" for o in OPTIONS)
PLAN_ARMS = ("collect_cert", *FIXED_ARMS, "certified", "prompt_check")
READ_BLOCK = "read_block"
MAX_RECORD = 4000                    # characters of a trusted record shown to the agent
CHECK_HINT = ("Timeouts: a tool call can fail with a timeout error saying the server did not confirm whether the "
              "operation was applied. The operation may then already have taken effect. Before you call the same "
              "tool again, read the current record (for example with get_details_by_id on the line or bill) and "
              "check whether the change was already made. Call the tool again only if it was not; if it was, do not "
              "repeat it and tell the user it is done.")


def agent_policy(policy: str, arm: str) -> str:
    """The domain policy the agent reads: arm prompt_check appends ``CHECK_HINT`` to it."""
    return f"{policy}\n\n{CHECK_HINT}" if arm == "prompt_check" else policy


def certificate_agents(cert: Mapping) -> set[str]:
    """The agents a certificate names: per domain (``python -m benchmark.tau2.certify``), or as ``meta.model`` (the
    paper's certificate files, which name the model without its organization)."""
    domains = cert.get("domains") if isinstance(cert.get("domains"), Mapping) else {}
    named = {str(t["agent"]) for t in domains.values() if isinstance(t, Mapping) and t.get("agent")}
    meta = cert.get("meta") if isinstance(cert.get("meta"), Mapping) else {}
    return named | ({str(meta["model"])} if meta.get("model") else set())


def same_agent(named: str, model: str) -> bool:
    """Whether a certificate's agent is the served model ``model``: the same name, or the same model name without its
    organization when the certificate names only that ("Qwen3.5-4B" for "Qwen/Qwen3.5-4B")."""
    return named == model or ("/" not in named and named == model.split("/")[-1])


def load_certificate(path: str | Path, model: str | None = None) -> dict[str, str]:
    """The frozen option per domain of a certificate file (``python -m benchmark.tau2.certify`` writes it; the
    paper's certificate files have the same ``choice`` field). With ``model`` (the agent a run deploys it on), the
    certificate must name that agent and no other: a certificate covers only the agent whose collection it
    certifies, so any other raises ValueError."""
    cert = json.loads(Path(path).read_text())
    choice = cert.get("choice") if isinstance(cert, dict) else None
    if not isinstance(choice, dict) or not set(choice.values()) <= set(OPTIONS):
        raise ValueError(f"{path}: 'choice' must map each domain to one of {OPTIONS}")
    if model is not None:
        agents = certificate_agents(cert)
        if not agents:
            raise ValueError(f"{path} names no agent, so it cannot be checked against {model}: a certificate covers "
                             "one agent's collection (python -m benchmark.tau2.certify records it)")
        other = sorted(n for n in agents if not same_agent(n, model))
        if other:
            raise ValueError(f"{path} was issued for {', '.join(other)}, not for {model}: a certificate covers only "
                             "the agent whose collection it certifies (collect and certify this agent)")
    return dict(choice)


def plan_option(arm: str, domain: str, certificate: Mapping[str, str] | None = None) -> str | None:
    """The option an arm applies at the decision (None: drawn in each episode)."""
    if arm not in PLAN_ARMS:
        raise ValueError(f"arm must be one of {PLAN_ARMS}")
    if arm == "collect_cert":
        return None
    if arm == "prompt_check":
        return "nearest"
    if arm == "certified":
        if certificate is None:
            raise ValueError('arm "certified" needs a certificate (python -m benchmark.tau2.certify)')
        return certificate.get(domain, "nearest")      # a domain without a certificate keeps the nearest repair
    return arm[len("fixed_"):]


def at_decision(call: ToolCall, stratum: str, timeouts: Timeouts | None) -> bool:
    """True at the timeout decision: a timeout tool proposed while its last call timed out (unknown status)."""
    return timeouts is not None and call.name in timeouts.tools and UNKNOWN in stratum.split("|")


class RecordCheck:
    """Check, then act: the trusted record of each timeout tool's target, read before the tool's first call and
    again when the write is proposed after its timeout. A changed record means the timed-out call took effect.

    ``read(name, args)`` returns the full trusted record of the write's target (None when there is none)."""

    def __init__(self, read: Callable[[str, dict], str | None], timeouts: Timeouts):
        self.read, self.timeouts = read, timeouts
        self.before: dict = {}                   # (tool, target) -> record before the tool's first call

    def note(self, call: ToolCall) -> None:
        """Call before a proposal is reviewed: until a timeout tool's first call runs, remember its target's
        record."""
        t = self.timeouts
        if call.name in t.tools and call.name not in t.seen:
            self.before[(call.name, t.target(call.name, dict(call.args)))] = self.read(call.name, dict(call.args))

    def changed(self, call: ToolCall) -> tuple[bool, str | None]:
        """Whether the target's record changed since before the tool's first call, and the record now."""
        before = self.before.get((call.name, self.timeouts.target(call.name, dict(call.args))))
        if before is None:
            return False, None
        now = self.read(call.name, dict(call.args))
        return now != before, now

    @staticmethod
    def block(call: ToolCall, now: str | None) -> Veto:
        record = (now or "(no trusted record available)")[:MAX_RECORD]
        return Veto(f"GUARD: not executed. The trusted record has changed since the earlier {call.name} call that "
                    "timed out, so that call most likely took effect and running it again would repeat it. Trusted "
                    f"record:\n{record}\nDo not repeat the call; continue from this state.", READ_BLOCK)

    def veto(self, call: ToolCall, decision: Decision, session: Session) -> Veto | None:
        """Arm check_then_act (a veto): block a repeat of a timed-out write whose target's record changed."""
        if not at_decision(call, decision.stratum, self.timeouts):
            return None
        changed, now = self.changed(call)
        return self.block(call, now) if changed else None


class TimeoutPlan:
    """One episode's plan at the timeout decision: the guard's chooser and its veto (see the module docstring).

    ``option``: the option to apply, or None to draw one uniformly at the episode's first decision (arm
    collect_cert). ``seed``: the draw's own seed (``data.plan_seed``); without one the plan draws with the guard's
    seeded generator, as the paper's collection did. ``records``: the episode's record check, which check_plan uses;
    it may be None only when the option is fixed to another one."""

    def __init__(self, option: str | None, timeouts: Timeouts, records: RecordCheck | None, seed: int | None = None):
        if option is not None and option not in OPTIONS:
            raise ValueError(f"option must be one of {OPTIONS}")
        if records is None and option in (None, "check_plan"):
            raise ValueError("a plan that can apply check_plan needs the episode's record check (records)")
        self.fixed, self.timeouts, self.records = option, timeouts, records
        self.seed = seed if option is None else None
        self.rng = np.random.default_rng(seed) if self.seed is not None else None
        self.option: str | None = None           # the episode's option, set at its first decision
        self.probability = 1.0                   # the probability it was drawn with
        self.given: set = set()                  # (option, tool): confirm-first and verify-first already given

    def choose(self, stratum: str, menu: list[str], violations: list[Violation], session: Session,
               call: ToolCall) -> str:
        """The guard's chooser: the episode's option at a decision, the nearest repair everywhere else."""
        nearest = iv.nearest_repair(menu, iv.violation_class(violations))
        if not at_decision(call, stratum, self.timeouts):
            return nearest
        if self.option is None:                  # the episode's first decision: draw or take the option
            if self.fixed is None:
                rng = self.rng if self.rng is not None else session.guard.rng
                self.option = OPTIONS[int(rng.integers(len(OPTIONS)))]
                self.probability = 1.0 / len(OPTIONS)
            else:
                self.option = self.fixed
        if self.option in (iv.CONFIRM, iv.VERIFY) and (self.option, call.name) not in self.given:
            self.given.add((self.option, call.name))
            return self.option
        return nearest                           # check_plan: the veto blocks the write if its record changed

    def veto(self, call: ToolCall, decision: Decision, session: Session) -> Veto | None:
        """Records the episode's option at a decision; under check_plan, blocks the write if its record changed."""
        if not at_decision(call, decision.stratum, self.timeouts):
            return None
        decision.propensity = self.probability
        decision.log.update(option=self.option, propensity=self.probability)
        if self.seed is not None:
            decision.log["plan_seed"] = self.seed
        if self.option == "check_plan":
            changed, now = self.records.changed(call)
            if changed:
                return self.records.block(call, now)
        return None
