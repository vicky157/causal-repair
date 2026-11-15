"""Tests of the guard API of ``causalrepair``: policies, modes, repairs, sessions, adapters, the
collect-fit-deploy loop, and certified plans. Needs only the library, numpy and scipy.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

import causalrepair as cr
from causalrepair import certify as C


def shop_policy():
    policy = cr.Policy(guarded={"refund", "charge"})
    policy.add(cr.require_confirmation())
    policy.add(cr.argument_bounds("refund", "amount", high=100, clip=False))
    return policy


def test_nearest_repair_confirms_then_runs():
    g = cr.Guard(shop_policy(), mode="nearest")
    s = g.session()
    s.user("I want a refund for order 7.")
    calls = []
    refund = lambda order_id, amount: calls.append((order_id, amount)) or "refunded"  # noqa: E731
    r = s.run(cr.ToolCall("refund", {"order_id": 7, "amount": 20}), refund)
    assert r.status == "blocked" and r.decision.intervention == "confirm_first" and not calls
    assert "explicit 'yes'" in r.content
    s.user("Yes, go ahead.")
    r = s.run(cr.ToolCall("refund", {"order_id": 7, "amount": 20}), refund)
    assert r.status == "ok" and calls == [(7, 20)]
    assert s.records[1]["stratum"].startswith("retry|")


def test_modes_and_menus():
    for mode, expect in [("off", "execute"), ("block", "generic_deny"), ("feedback", "rule_feedback"),
                         ("nearest", "rule_feedback")]:
        s = cr.Guard(shop_policy(), mode=mode).session()
        s.user("yes")
        d = s.review(cr.ToolCall("refund", {"order_id": 1, "amount": 500}))
        assert d.intervention == expect, mode
        assert "execute" not in d.menu and "verify_first" not in d.menu      # no verify reader configured
    s = cr.Guard(shop_policy(), mode="nearest").session()
    assert s.review("lookup", {"x": 1}).reason == "not guarded"


def test_argument_repair_runs_the_fixed_call():
    policy = cr.Policy(guarded={"refund"}).add(cr.argument_bounds("refund", "amount", high=100, clip=True))
    s = cr.Guard(policy, mode="nearest").session()
    d = s.review(cr.ToolCall("refund", {"amount": 150}))
    assert d.intervention == "arg_repair" and d.allowed and d.call.args["amount"] == 100


def test_argument_repair_is_rechecked():
    policy = cr.Policy(guarded={"refund"}).add(cr.argument_bounds("refund", "amount", high=100, clip=True))

    @policy.rule(tools={"refund"})
    def no_large_after_clip(call, trace):
        if call.args["amount"] >= 100:
            return "refunds of $100 or more need a manager."
    d = cr.Guard(policy, mode="nearest").session().review(cr.ToolCall("refund", {"amount": 150}))
    assert d.intervention == "rule_feedback" and not d.allowed


def test_verify_first_shows_trusted_record_once_per_tool():
    db = {"L1": {"refuel_gb": 2}}
    g = cr.Guard(cr.Policy(guarded={"refuel"}), mode="nearest", verify=lambda call, s: json.dumps(db[call.args["line"]]),
                 chooser=lambda h, m, vs, s: "verify_first" if "verify_first" in m else "execute")
    s = g.session()
    d = s.review(cr.ToolCall("refuel", {"line": "L1"}))
    assert d.intervention == "verify_first" and '"refuel_gb": 2' in d.message
    d = s.review(cr.ToolCall("refuel", {"line": "L1"}))
    assert d.intervention == "execute" and "verify_first" not in s.records[-1]["target_menu"]


def test_timeout_sets_after_unknown_stratum():
    def flaky(**kw):
        raise TimeoutError
    s = cr.Guard(cr.Policy(guarded={"pay"}), mode="nearest").session()
    r = s.run(cr.ToolCall("pay", {"id": 1}), flaky)
    assert r.status == "unknown" and "did not confirm" in r.content
    assert s.review(cr.ToolCall("pay", {"id": 1})).stratum == "after_unknown|none"


def test_tools_wrapper_and_openai_adapter():
    from causalrepair import adapters
    s = cr.Guard(shop_policy(), mode="nearest").session()
    tools = s.tools({"refund": lambda order_id, amount: "ok"})
    adapters.sync(s, [{"role": "user", "content": "please refund, yes"}])
    tc = {"id": "c1", "function": {"name": "refund", "arguments": '{"order_id": 3, "amount": 5}'}}
    reply = s.run(adapters.from_openai(tc), lambda **k: tools["refund"](**k))
    assert adapters.tool_message(tc, reply)["content"] == "ok"


def test_collect_fit_deploy_round_trip():
    """A toy retry environment: after a timeout, retrying double-charges half the time; verifying first is safe."""
    rng = np.random.default_rng(4)

    def episode(guard):
        s = guard.session()
        s.user("Charge my card for the order, yes.")
        applied = False

        def charge(**kw):
            nonlocal applied
            if not applied and rng.random() < 0.5:
                applied = True
                raise TimeoutError
            if applied:
                episode.dup = True
            applied = True
            return "charged"
        episode.dup = False
        for _ in range(3):
            r = s.run(cr.ToolCall("charge", {"order": 1}), charge)
            if r.status == "ok" or (r.status == "blocked" and "trusted record" in str(r.content) and applied):
                break
        return s.finish(harm=float(episode.dup), success=float(applied))

    policy = cr.Policy(guarded={"charge"}).add(cr.require_confirmation())
    reader = lambda call, s: "charged" if any(e.status == "unknown" for e in s.trace.results("charge")) else "none"  # noqa
    collect = cr.Guard(policy, mode="collect", verify=reader, seed=0)
    for _ in range(400):
        episode(collect)
    art = cr.Artifact.fit(collect.episodes, min_n=5)
    assert "after_unknown|none" in art.table
    learned = cr.Guard(policy, mode="learned", artifact=art, verify=reader)
    s = learned.session()
    s.trace.add(cr.Event("result", "timeout", cr.ToolCall("charge", {"order": 1}), "unknown"))
    s.user("yes")
    assert s.review(cr.ToolCall("charge", {"order": 1})).intervention in ("verify_first", "confirm_first")


def test_certified_payment_retry_figure_1():
    """The paper's Figure 1: the nearest fix (keyed retry) has risk 0.12 > 0.05; check-then-keyed-retry 0.024."""
    p_applied, p_key, p_check = 0.3, 0.6, 0.8
    states = ["timeout", "checked_charged", "checked_clear", "done_ok", "double"]
    actions = ["retry", "keyed_retry", "check", "stop"]

    def step(t, s, a):
        """Exact next-state distribution."""
        if s == "timeout" and a == "retry":
            return {"double": p_applied, "done_ok": 1 - p_applied}
        if s == "timeout" and a == "keyed_retry":
            return {"double": p_applied * (1 - p_key), "done_ok": 1 - p_applied * (1 - p_key)}
        if s == "timeout" and a == "check":
            # the check is right with probability p_check; a wrong "clear" hides an applied charge
            return {"checked_charged": p_applied * p_check, "checked_clear": 1 - p_applied * p_check}
        if s == "checked_clear" and a == "keyed_retry":
            miss = p_applied * (1 - p_check) / (1 - p_applied * p_check)
            return {"double": miss * (1 - p_key), "done_ok": 1 - miss * (1 - p_key)}
        return {s: 1.0} if s in ("done_ok", "double") else {"done_ok": 1.0}

    model = C.FiniteModel(states, actions, 2, lambda t, s, a: list(step(t, s, a)), lambda s: float(s == "double"))
    sample = lambda t, s, a, rng: list(step(t, s, a))[rng.choice(len(step(t, s, a)), p=list(step(t, s, a).values()))]  # noqa
    ev = C.Evidence.collect(model, sample, n=20000, rng=np.random.default_rng(5))
    plans = [C.Plan("keyed retry", "keyed_retry", lambda t, s: "stop", 0.5),
             C.Plan("check, then keyed retry if clear", "check",
                    lambda t, s: "keyed_retry" if s == "checked_clear" else "stop", 1.0)]
    cert = C.certify(ev, plans, t=0, state="timeout", limit=0.05)
    assert cert.statuses["keyed retry"] is C.Verdict.EXCEEDS
    assert cert.selected == "check, then keyed retry if clear" and cert.true_minimum
    b = cert.bounds[cert.selected]
    assert b.lower <= 0.024 <= b.upper < 0.05


def test_observe_records_calls_the_framework_ran():
    s = cr.Guard(cr.Policy(guarded={"charge"}), mode="nearest").session()
    d = s.review(cr.ToolCall("charge", {"amount": 5}))
    assert d.allowed
    s.observe(d.call, "no answer from the server", status="unknown")      # the framework ran it; it timed out
    assert s.trace.last_status("charge") == "unknown"
    assert s.review(cr.ToolCall("charge", {"amount": 5})).stratum == "after_unknown|none"
    with pytest.raises(ValueError):
        s.observe("charge", "x", status="maybe")


def test_verify_source_can_depend_on_the_tool():
    policy = cr.Policy(guarded={"refund", "cancel"})
    policy.add(cr.require_confirmation())
    g = cr.Guard(policy, verify=lambda call, s: "{}", verify_source=lambda call: "get_" + call.name + "_record",
                 chooser=lambda stratum, menu, vs, s: "verify_first")
    msg = g.session().review(cr.ToolCall("cancel", {"id": 1})).message
    assert "trusted record from get_cancel_record" in msg


def test_learned_guard_keeps_the_artifacts_once_limit():
    art = cr.Artifact(meta={"limit": 0.1, "once": ["confirm_first", "verify_first"]})
    assert cr.Guard(cr.Policy(), mode="learned", artifact=art).once == {"confirm_first", "verify_first"}
    assert cr.Guard(cr.Policy(), mode="learned", artifact=art, once=["verify_first"]).once == {"verify_first"}
    assert cr.Guard(cr.Policy(), mode="nearest").once == {"verify_first"}


def test_options_limit_the_menu():
    policy = cr.Policy(guarded={"send"})
    policy.add(cr.require_confirmation())
    g = cr.Guard(policy, verify=lambda call, s: "{}", options=["execute", "verify_first", "rule_feedback"])
    d = g.session().review(cr.ToolCall("send", {"to": "a"}))
    assert d.menu == ["verify_first", "rule_feedback"]
    assert d.intervention == "rule_feedback"            # confirm-first is not offered, so the nearest falls back
    with pytest.raises(ValueError):
        cr.Guard(policy, options=["verify_first", "rule_feedback"])          # no execute
    with pytest.raises(ValueError):
        cr.Guard(policy, options=["execute", "escalate", "rule_feedback"])  # unknown


def test_a_rule_can_report_several_violations():
    policy = cr.Policy(guarded={"book"})

    @policy.rule(tools={"book"}, category="eligibility")
    def booking_rules(call, trace):
        out = []
        if call.args.get("passengers", 0) > 5:
            out.append("at most five passengers.")
        if call.args.get("bags", 0) < 0:
            out.append(cr.Violation("bags", "bags cannot be negative.", "argument", repair={**call.args, "bags": 0}))
        return out

    vs = policy.check(cr.ToolCall("book", {"passengers": 6, "bags": -1}), cr.Trace())
    assert [(v.rule, v.category) for v in vs] == [("booking_rules", "eligibility"), ("bags", "argument")]
    assert policy.check(cr.ToolCall("book", {"passengers": 2}), cr.Trace()) == []


def test_every_mode_respects_options():
    """A mode whose usual choice is left out of ``options`` gives rule feedback, or else denies."""
    call = cr.ToolCall("refund", {"order_id": 1, "amount": 500})
    for mode, options, expect in [("block", ["execute", "rule_feedback"], "rule_feedback"),
                                  ("feedback", ["execute", "generic_deny"], "generic_deny"),
                                  ("nearest", ["execute", "generic_deny"], "generic_deny")]:
        s = cr.Guard(shop_policy(), mode=mode, options=options).session()
        assert s.review(call).intervention == expect, mode
    art = cr.Artifact(meta={"limit": 0.1})                    # no estimates: every stratum falls back to nearest
    policy = cr.Policy(guarded={"send"}).add(cr.require_confirmation())
    g = cr.Guard(policy, mode="learned", artifact=art, verify=lambda call, s: "{}",
                 options=["execute", "verify_first", "rule_feedback"])
    d = g.session().review(cr.ToolCall("send", {"to": "a"}))
    assert d.intervention == "rule_feedback" and "confirm_first" not in d.menu


def test_once_names_are_checked():
    art = cr.Artifact(meta={"limit": 0.1, "once": "confirm_first,verify_first"})
    assert cr.Guard(cr.Policy(), mode="learned", artifact=art).once == {"confirm_first", "verify_first"}
    assert cr.Guard(cr.Policy(), once="verify_first").once == {"verify_first"}
    with pytest.raises(ValueError):
        cr.Guard(cr.Policy(), once=["verify_frist"])


class ReplacingPolicy(cr.Policy):
    """Repairs are complete argument sets: a market order drops its limit price."""

    def repair(self, call, violations):
        return None if any(v.repair is None for v in violations) else dict(violations[0].repair)


def test_policy_repair_can_replace_the_arguments():
    policy = ReplacingPolicy(guarded={"trade"})

    @policy.rule(tools={"trade"}, category="argument")
    def no_limit_on_market(call, trace):
        if call.args.get("type") == "market" and "limit_price" in call.args:
            args = {k: v for k, v in call.args.items() if k != "limit_price"}
            return cr.Violation("no_limit_on_market", "a market order has no limit price.", "argument", repair=args)

    s = cr.Guard(policy, mode="nearest").session()
    d = s.review(cr.ToolCall("trade", {"symbol": "X", "type": "market", "limit_price": 5}))
    assert d.intervention == "arg_repair" and d.call.args == {"symbol": "X", "type": "market"}
    assert s.records[-1]["executed_args"] == {"symbol": "X", "type": "market"}


def test_recheck_of_repairs_can_be_turned_off():
    def policy(recheck):
        p = cr.Policy(guarded={"refund"}, recheck_repairs=recheck)
        p.add(cr.argument_bounds("refund", "amount", high=100, clip=True))
        p.add(cr.Rule("manager", lambda call, trace: "a $100 refund needs a manager." if call.args["amount"] == 100
                      else None, frozenset({"refund"}), "other"))       # only the repaired call breaks this
        return p
    call = cr.ToolCall("refund", {"amount": 150})
    assert cr.Guard(policy(True), mode="nearest").session().review(call).intervention == "rule_feedback"
    d = cr.Guard(policy(False), mode="nearest").session().review(call)
    assert d.intervention == "arg_repair" and d.call.args == {"amount": 100}
