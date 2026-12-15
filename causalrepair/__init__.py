"""causalrepair: policy-constrained causal repair for tool-using agents.

Attach a guard to any agent whose tool calls you can intercept:

    from causalrepair import Guard, Policy, ToolCall, require_confirmation

    policy = Policy(guarded={"refund"}).add(require_confirmation())
    guard = Guard(policy, mode="nearest")
    s = guard.session()
    s.user("Refund order 42, yes please.")
    reply = s.run(ToolCall("refund", {"order_id": 42}), refund)

Frameworks that run tools themselves: ``session.call(call, execute)``; async tools: ``await session.arun(...)``;
chat formats (OpenAI-style, Anthropic): ``causalrepair.adapters``. Learned mode: collect randomized logs
(``mode="collect"``, optionally ``log="collect.jsonl"``), fit ``Artifact.fit(guard.episodes)``, deploy with
``mode="learned"``. Certified mode for finite, resettable environments: ``causalrepair.certify``.
"""
from . import adapters, certify, interventions
from .guard import MODES, Guard, Reply, Session
from .interventions import Intervention
from .learn import Artifact, load_episodes
from .policy import (Policy, Rule, argument_bounds, forbid, must_match_request, no_repeat_after_success,
                     require_confirmation)
from .trial import Gate, MenuEffects, TrialCertificate, menu_effects, trial_certificate
from .types import Decision, Event, ToolCall, ToolResult, Trace, Veto, Violation

__version__ = "0.4.0"
__all__ = ["Guard", "Session", "Reply", "MODES", "Policy", "Rule", "Violation", "ToolCall", "Trace", "Event",
           "Decision", "ToolResult", "Veto", "Artifact", "load_episodes", "Intervention", "require_confirmation",
           "forbid", "argument_bounds", "must_match_request", "no_repeat_after_success", "adapters", "certify",
           "interventions", "Gate", "TrialCertificate", "trial_certificate", "MenuEffects", "menu_effects"]
