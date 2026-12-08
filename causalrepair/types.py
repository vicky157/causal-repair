"""Basic types: a proposed tool call, a policy violation, the trace the guard reads, and its decision."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

# Words that count as the user's explicit approval in the latest user message.
AFFIRM = re.compile(r"\b(yes|yeah|yep|yup|sure|confirm(ed)?|go ahead|proceed|please do|do it|correct|"
                    r"that'?s right|sounds good|absolutely|ok(ay)?)\b", re.I)
# An approval word taken back by a negation just before it in its sentence ("not sure", "don't proceed",
# "never confirmed") ...
NEGATED_BEFORE = re.compile(r"(\bnot|n't|\bnever)\W+(\w+\W+){0,2}$", re.I)
# ... or right after it in its sentence ("absolutely not", "okay, not yet").
NEGATED_AFTER = re.compile(r"^\W*not\b", re.I)
# A sentence that refuses, pauses or defers ("No, ...", "Wait.", "Stop!", "Hold on,", "Not now.").
REFUSAL = re.compile(r"^\W*(no|nope|stop|wait|hold on|cancel|not now|not yet)\s*([,.!?;:]|$)", re.I)
SENTENCE_END = re.compile(r"[.!?;\n]")


def sentences(text: str) -> list[str]:
    """``text`` cut after each sentence end (``SENTENCE_END``); each piece keeps its end mark."""
    cuts = [0, *(e.end() for e in SENTENCE_END.finditer(text)), len(text)]
    return [text[a:b] for a, b in zip(cuts, cuts[1:]) if b > a]


def affirms(text: str, pattern: re.Pattern = AFFIRM) -> bool:
    """True if ``text`` approves: some sentence has an approval word that is not negated in that sentence ("I'm not
    sure", "don't proceed", "absolutely not"), and no sentence refuses, pauses or defers ("No, ...", "Wait.", "Not
    now."). A negation counts only in the approval's own sentence, before or after the word: "I don't mind. Go
    ahead." and "Go ahead. Not tomorrow, today." approve; "Yes. Not now." and "Yes, go ahead. No, wait." do not.

    ``pattern.search(text)`` alone is the *strict* rule: any approval word anywhere, so it also accepts "No, do
    not proceed". The tau2-bench port in ``benchmark/tau2`` keeps the strict rule so that it reproduces the
    recorded runs. This check is a heuristic: for important actions, bind the approval to the exact call."""
    parts = sentences(text)
    if any(REFUSAL.search(s) for s in parts):
        return False
    for s in parts:
        for m in pattern.finditer(s):
            if not (NEGATED_BEFORE.search(s[max(0, m.start() - 30):m.start()]) or NEGATED_AFTER.search(s[m.end():])):
                return True
    return False


@dataclass(frozen=True)
class ToolCall:
    """A tool call the agent proposes: a tool name and its arguments."""
    name: str
    args: Mapping[str, Any] = field(default_factory=dict)
    id: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("a tool call needs a nonempty name")
        object.__setattr__(self, "args", dict(self.args))

    def with_args(self, args: Mapping[str, Any]) -> ToolCall:
        """The same call with new arguments (used by argument repair)."""
        return ToolCall(self.name, dict(args), self.id)

    def key(self) -> str:
        """A stable identity of the call: tool name and canonical arguments."""
        return self.name + json.dumps(self.args, sort_keys=True, default=str)

    def __str__(self) -> str:
        a = ", ".join(f"{k}={v!r}" for k, v in self.args.items())
        return f"{self.name}({a})"


@dataclass(frozen=True)
class Violation:
    """One broken rule.

    ``category`` groups rules for the risk model (for example "confirmation", "argument", "eligibility").
    ``repair`` gives replacement arguments when a deterministic fix keeps the user's intent.
    ``suggests`` names the intervention the rule's author recommends (for example "confirm_first").
    """
    rule: str
    message: str
    category: str = "other"
    repair: Mapping[str, Any] | None = None
    guidance: str = ""
    suggests: str | None = None

    def as_dict(self) -> dict:
        return dict(rule=self.rule, message=self.message, category=self.category,
                    repair=dict(self.repair) if self.repair is not None else None, guidance=self.guidance,
                    suggests=self.suggests)


@dataclass(frozen=True)
class Event:
    """One thing that happened in an episode.

    kind: "user", "assistant", "call" (a call that ran), "result" (its output), or "guard" (a guard decision).
    status: for results, "ok", "error" or "unknown" (the call may or may not have taken effect).
    """
    kind: str
    content: Any = None
    call: ToolCall | None = None
    status: str = "ok"


class Trace:
    """What the guard knows about the episode so far: user and agent messages, calls, results, decisions.

    The guard treats user messages, tool results and its own records as trusted; it never reads the agent's
    claims as facts.

    ``context`` holds the facts your application set for this episode, such as who is logged in
    (``guard.session(customer_id=...)``). In a session it is ``session.context`` itself, so later changes are seen.
    Fill it from your own code only, never from what the agent says.
    """

    def __init__(self, events: Iterable[Event] = (), context: dict | None = None) -> None:
        self.events: list[Event] = list(events)
        self.context: dict = context if context is not None else {}

    def add(self, event: Event) -> None:
        self.events.append(event)

    # ---- user messages
    def user_texts(self) -> list[str]:
        return [str(e.content) for e in self.events if e.kind == "user" and e.content]

    def last_user_text(self) -> str:
        texts = self.user_texts()
        return texts[-1] if texts else ""

    def user_affirmed(self, pattern: re.Pattern = AFFIRM) -> bool:
        """True if the latest user message approves ("yes", "go ahead", ...) and does not take it back
        ("No, do not proceed", "I'm not sure"): see :func:`affirms`."""
        return affirms(self.last_user_text(), pattern)

    # ---- calls and results
    def calls(self, name: str | None = None) -> list[ToolCall]:
        """Calls that ran (in order), optionally of one tool."""
        return [e.call for e in self.events if e.kind == "call" and e.call and (name is None or e.call.name == name)]

    def results(self, name: str | None = None) -> list[Event]:
        return [e for e in self.events if e.kind == "result" and e.call and (name is None or e.call.name == name)]

    def last_status(self, name: str) -> str | None:
        """Status of the last result of a tool: "ok", "error", "unknown", or None if it never ran."""
        rs = self.results(name)
        return rs[-1].status if rs else None

    def guard_decisions(self) -> list[dict]:
        return [e.content for e in self.events if e.kind == "guard"]


@dataclass(frozen=True)
class ToolResult:
    """What an executor (:meth:`Session.call`) can return to set a call's status itself: "ok", "error", or
    "unknown" when the call may or may not have taken effect. Any other return value is the result, status "ok"."""
    content: Any
    status: str = "ok"

    def __post_init__(self) -> None:
        if self.status not in ("ok", "error", "unknown"):
            raise ValueError('status must be "ok", "error" or "unknown"')


@dataclass(frozen=True)
class Veto:
    """Returned by a veto (``Guard(vetoes=[...])``) to stop a call the guard reviewed: the call does not run, the
    agent sees ``message``, and the log records ``name`` as the chosen intervention (``reason``: default ``name``)."""
    message: str
    name: str = "veto"
    reason: str | None = None


@dataclass
class Decision:
    """What the guard decided about one proposed call.

    ``allowed`` is True when a call should run; ``call`` is then the call to run (possibly with repaired
    arguments). Otherwise ``message`` is what to return to the agent in place of the tool's result. ``log`` is the
    decision's log record (``session.records``) for a reviewed call: a veto may add fields to it.
    """
    intervention: str
    allowed: bool
    call: ToolCall
    proposed: ToolCall
    message: str | None
    violations: list[Violation]
    stratum: str
    menu: list[str]
    nearest: str
    propensity: float = 1.0
    reason: str = ""
    log: dict | None = field(default=None, repr=False, compare=False)

    def record(self) -> dict:
        """A JSON-ready record of the decision, for logs and for fitting a guard."""
        return dict(tool=self.proposed.name, args=dict(self.proposed.args),
                    violations=[v.as_dict() for v in self.violations], stratum=self.stratum, menu=list(self.menu),
                    nearest=self.nearest, chosen=self.intervention, propensity=self.propensity,
                    executed=self.allowed, executed_args=dict(self.call.args) if self.allowed else None,
                    reason=self.reason)
