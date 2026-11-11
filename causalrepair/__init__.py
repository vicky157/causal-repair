"""causalrepair: policy-constrained causal repair for tool-using agents.

Attach a guard to any agent whose tool calls you can intercept:

    from causalrepair import Guard, Policy, ToolCall, require_confirmation

    policy = Policy(guarded={"refund"}).add(require_confirmation())
    guard = Guard(policy, mode="nearest")
    s = guard.session()
    s.user("Refund order 42, yes please.")
    reply = s.run(ToolCall("refund", {"order_id": 42}), refund)

Learned mode: collect randomized logs (``mode="collect"``), fit ``Artifact.fit(guard.episodes)``, deploy with
``mode="learned"``. Certified mode for finite, resettable environments: ``causalrepair.certify``.
"""
from . import certify, interventions
from .guard import MODES, Guard, Reply, Session
from .interventions import Intervention
from .learn import Artifact
from .policy import (Policy, Rule, argument_bounds, forbid, must_match_request, no_repeat_after_success,
                     require_confirmation)
from .types import Decision, Event, ToolCall, Trace, Violation

__version__ = "0.1.0"
__all__ = ["Guard", "Session", "Reply", "MODES", "Policy", "Rule", "Violation", "ToolCall", "Trace", "Event",
           "Decision", "Artifact", "Intervention", "require_confirmation", "forbid", "argument_bounds",
           "must_match_request", "no_repeat_after_success", "certify", "interventions"]
