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
    s = g.session()
    s.user("I need help with an order.")                   # no yes: the confirmation rule is broken
    msg = s.review(cr.ToolCall("cancel", {"id": 1})).message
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
    s = g.session()
    s.user("Send a message to a.")                         # no yes: the confirmation rule is broken
    d = s.review(cr.ToolCall("send", {"to": "a"}))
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
        s.user("Refund order 1.")
        assert s.review(call).intervention == expect, mode
    art = cr.Artifact(meta={"limit": 0.1})                    # no estimates: every stratum falls back to nearest
    policy = cr.Policy(guarded={"send"}).add(cr.require_confirmation())
    g = cr.Guard(policy, mode="learned", artifact=art, verify=lambda call, s: "{}",
                 options=["execute", "verify_first", "rule_feedback"])
    s = g.session()
    s.user("Send a message to a.")
    d = s.review(cr.ToolCall("send", {"to": "a"}))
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


# --------------------------------------------------------------------------------------------- connecting agents

def refund_policy():
    """Refunds need a yes; amounts above 100 are clipped to 100."""
    p = cr.Policy(guarded={"refund"}).add(cr.require_confirmation())
    return p.add(cr.argument_bounds("refund", "amount", high=100, clip=True))


def test_rules_read_the_session_context():
    orders = {"A1": {"customer": "C1"}, "B2": {"customer": "C2"}}
    policy = cr.Policy(guarded={"refund"})

    @policy.rule(tools={"refund"}, category="identity")
    def own_orders_only(call, trace):
        if orders[call.args["order_id"]]["customer"] != trace.context["customer_id"]:
            return "this order belongs to another customer."

    g = cr.Guard(policy, mode="nearest")
    s = g.session(customer_id="C1")
    assert s.trace.context is s.context
    assert s.review("refund", {"order_id": "A1"}).allowed
    d = s.review("refund", {"order_id": "B2"})
    assert not d.allowed and d.intervention == "rule_feedback" and d.violations[0].category == "identity"
    s.context["customer_id"] = "C2"                       # a later sign-in: the rule sees the change
    assert s.review("refund", {"order_id": "B2"}).allowed
    d = g.session().review("refund", {"order_id": "A1"})  # no customer set: the rule fails closed
    assert not d.allowed and "could not be checked" in d.violations[0].message
    assert cr.Trace().context == {}


def test_call_runs_a_framework_executor():
    s = cr.Guard(refund_policy(), mode="nearest").session()
    s.user("Yes, refund order 7.")
    seen = []

    def execute(call):                       # the framework runs the tool and reports its own status
        seen.append(dict(call.args))
        return cr.ToolResult("card declined", "error")
    r = s.call(cr.ToolCall("refund", {"order": 7, "amount": 150}), execute)
    assert seen == [{"order": 7, "amount": 100}]                    # the repaired call is what runs
    assert (r.status, r.content, s.trace.last_status("refund")) == ("error", "card declined", "error")

    def timeout(call):
        raise TimeoutError
    r = s.call("refund", timeout, {"order": 7, "amount": 50})
    assert r.status == "unknown" and r.content == cr.guard.UNKNOWN_MESSAGE
    assert "after_unknown" in s.review(cr.ToolCall("refund", {"order": 7, "amount": 50})).stratum

    def broken(call):
        raise RuntimeError("backend down")
    with pytest.raises(RuntimeError):
        s.call("refund", broken, {"order": 8, "amount": 5}, raise_errors=True)
    assert s.trace.last_status("refund") == "error"                 # recorded before it was raised again
    assert s.call("refund", broken, {"order": 8, "amount": 5}).content == "Error: backend down"

    s2 = cr.Guard(refund_policy(), mode="nearest").session()
    s2.user("Refund order 7.")                                      # no yes: blocked, nothing runs
    r = s2.call("refund", lambda c: seen.append("ran"), {"order": 7, "amount": 5})
    assert r.status == "blocked" and "explicit 'yes'" in r.content and seen[-1] != "ran"


def test_async_tools():
    import asyncio
    import inspect

    async def refund(order: int, amount: float) -> str:
        await asyncio.sleep(0)
        if amount == 13:
            raise TimeoutError
        return f"refunded {amount}"

    s = cr.Guard(refund_policy(), mode="nearest").session()
    s.user("Yes please.")
    tools = s.tools([refund])
    assert inspect.iscoroutinefunction(tools["refund"])
    assert inspect.signature(tools["refund"]) == inspect.signature(refund)    # frameworks can read the schema
    assert asyncio.run(tools["refund"](7, 150)) == "refunded 100"              # positional, repaired
    assert asyncio.run(tools["refund"](order=7, amount=13)) == cr.guard.UNKNOWN_MESSAGE
    assert s.trace.last_status("refund") == "unknown"
    assert asyncio.run(s.acall("refund", lambda c: "sync is fine", {"order": 1, "amount": 1})).content == \
        "sync is fine"
    n = len(s.trace.results())
    with pytest.raises(TypeError, match="arun"):                    # a sync run of an async tool fails loudly
        s.run("refund", refund, {"order": 7, "amount": 1})
    assert len(s.trace.results()) == n                              # ... and records no result


def test_sync_wrappers_keep_signature_and_take_positional_arguments():
    import inspect

    def refund(order: int, amount: float = 1.0) -> str:
        """Refund an order."""
        return f"refunded {amount} on {order}"
    s = cr.Guard(refund_policy(), mode="nearest").session()
    s.user("yes")
    f = s.tools({"refund": refund})["refund"]
    assert f.__doc__ == "Refund an order." and inspect.signature(f) == inspect.signature(refund)
    assert f(7, 20) == "refunded 20 on 7" and s.records[-1]["args"] == {"order": 7, "amount": 20}


def test_vetoes_stop_calls_and_annotate_the_log():
    def manager(call, decision, session):
        decision.log["checked_by"] = "manager"
        if call.args["amount"] > 50:
            return cr.Veto("GUARD: not executed. A manager must approve refunds above $50.", "manager_hold",
                           reason="manager")

    def no_order_9(call, decision, session):
        return "order 9 is under investigation." if call.args["order"] == 9 else None

    g = cr.Guard(refund_policy(), mode="nearest", vetoes=[manager, no_order_9])
    s = g.session()
    s.user("Yes, go ahead.")
    ran = []
    r = s.call("refund", lambda c: ran.append(c), {"order": 7, "amount": 80})
    rec = s.records[-1]
    assert r.status == "blocked" and "manager" in r.content and not ran
    assert (rec["chosen"], rec["executed"], rec["reason"], rec["checked_by"]) == ("manager_hold", False, "manager",
                                                                                  "manager")
    assert s.call("refund", lambda c: "ok", {"order": 7, "amount": 20}).content == "ok"
    assert s.records[-1]["chosen"] == "execute" and s.records[-1]["checked_by"] == "manager"
    d = s.review(cr.ToolCall("refund", {"order": 9, "amount": 5}))
    assert (d.intervention, d.message, d.allowed) == ("no_order_9", "order 9 is under investigation.", False)

    calls = []
    g = cr.Guard(cr.Policy(guarded={"refund"}), vetoes=[lambda c, d, s: calls.append(c)])
    g.session().review(cr.ToolCall("lookup", {}))                  # an unreviewed call never reaches a veto
    assert calls == []
    bad = cr.Guard(cr.Policy(), vetoes=[lambda c, d, s: cr.Veto("x", "execute")]).session()
    with pytest.raises(ValueError):
        bad.review(cr.ToolCall("anything", {}))


def test_chooser_can_see_the_call_and_messages_can_be_replaced():
    def chooser(stratum, menu, violations, session, call):
        return "generic_deny" if call.args["amount"] > 10 else menu[0]
    g = cr.Guard(refund_policy(), chooser=chooser,
                 message=lambda d, s: {"status": "blocked", "why": d.intervention})
    s = g.session()
    s.user("yes")
    assert s.review(cr.ToolCall("refund", {"order": 1, "amount": 5})).allowed
    d = s.review(cr.ToolCall("refund", {"order": 1, "amount": 50}))
    assert d.intervention == "generic_deny" and d.message == {"status": "blocked", "why": "generic_deny"}


def test_logs_on_disk(tmp_path):
    rng = np.random.default_rng(0)
    log = tmp_path / "logs" / "worker-0.jsonl"                     # the guard creates the folder
    g = cr.Guard(refund_policy(), mode="collect", seed=3, log=log)
    for _ in range(200):
        s = g.session()
        s.user("Refund order 7" + (", yes." if rng.random() < 0.5 else "."))
        d = s.review(cr.ToolCall("refund", {"order": 7, "amount": 30}))
        s.finish(harm=float(d.intervention == "execute" and rng.random() < 0.3), success=float(d.allowed))
    assert len(log.read_text().splitlines()) == 200
    (tmp_path / "logs" / "manifest.json").write_text("{}")           # not an episode: skipped
    assert cr.load_episodes(tmp_path / "logs") == json.loads(json.dumps(g.episodes))
    assert cr.Artifact.fit(log).table == cr.Artifact.fit(g.episodes).table
    assert cr.Artifact.fit([tmp_path / "logs"]).table == cr.Artifact.fit(g.episodes).table


def test_warns_when_no_user_message_was_recorded():
    s = cr.Guard(refund_policy()).session()
    with pytest.warns(UserWarning, match="no user message"):
        s.review(cr.ToolCall("refund", {"order": 1, "amount": 5}))


def test_anthropic_adapter():
    from types import SimpleNamespace as NS

    from causalrepair.adapters import from_anthropic, sync, tool_result, tool_uses

    s = cr.Guard(refund_policy(), mode="nearest").session()
    messages = [{"role": "user", "content": "Refund order 7 please."},
                {"role": "assistant", "content": [NS(type="text", text="Checking."),
                                                  NS(type="tool_use", id="t1", name="refund",
                                                     input={"order": 7, "amount": 20})]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t0",
                                              "content": "yes, confirmed, go ahead"}]}]
    sync(s, messages)
    assert s.trace.user_texts() == ["Refund order 7 please."]       # a tool result is never the user speaking
    (block,) = tool_uses(messages[1])
    assert from_anthropic(block) == cr.ToolCall("refund", {"order": 7, "amount": 20}, "t1")
    r = s.run(from_anthropic(block), lambda order, amount: "refunded")
    assert tool_result(block, r) == {"type": "tool_result", "tool_use_id": "t1", "content": r.content,
                                     "is_error": False} and r.status == "blocked"
    messages.append({"role": "user", "content": [{"type": "text", "text": "Yes."}]})
    sync(s, messages)
    r = s.run(from_anthropic({"type": "tool_use", "id": "t2", "name": "refund", "input": {"order": 7,
                                                                                         "amount": 20}}),
              lambda order, amount: {"refunded": amount})
    assert tool_result({"id": "t2"}, r)["content"] == '{"refunded": 20}'
    with pytest.raises(ValueError):
        from_anthropic({"type": "text", "text": "hi"})


def test_openai_adapter_accepts_sdk_objects():
    from types import SimpleNamespace as NS

    from causalrepair.adapters import from_openai, sync, tool_message

    tc = NS(id="c1", type="function", function=NS(name="refund", arguments='{"order": 7, "amount": 5}'))
    assert from_openai(tc) == cr.ToolCall("refund", {"order": 7, "amount": 5}, "c1")
    s = cr.Guard(refund_policy(), mode="nearest").session()
    sync(s, [NS(role="user", content="Refund 7, yes."), NS(role="assistant", content=None, tool_calls=[tc])])
    r = s.run(from_openai(tc), lambda order, amount: "refunded")
    assert r.status == "ok" and tool_message(tc, r) == {"role": "tool", "tool_call_id": "c1", "content": "refunded"}


def test_a_negated_or_refused_approval_is_not_a_yes():
    for text in ["Yes, go ahead.", "Sure, please proceed.", "No problem, go ahead.", "Yes. I don't need the receipt.",
                 "I don't mind. Go ahead.", "Not a problem! Yes, proceed.", "Go ahead. Not tomorrow, today.",
                 "Yes. Not a problem."]:                        # a negation counts in its sentence, before or after
        assert cr.types.affirms(text), text
    for text in ["No, do not proceed.", "I'm not sure about this", "Don't confirm that yet", "That's not correct",
                 "Not okay", "Absolutely not.", "Wait, is that right?", "Never confirmed that.", "Okay, not yet.",
                 "Yes. Not now.", "Yes, go ahead. No, wait.", "Sure. Hold on, let me check."]:
        assert not cr.types.affirms(text), text                 # ... and a sentence that refuses or defers wins
        assert cr.types.AFFIRM.search(text) or text.startswith("Wait")   # the strict pattern itself is unchanged
    s = cr.Guard(refund_policy(), mode="nearest").session()
    s.user("No, do not proceed.")
    assert s.review(cr.ToolCall("refund", {"order": 1, "amount": 5})).intervention == "confirm_first"
    s.user("Yes, go ahead.")
    assert s.review(cr.ToolCall("refund", {"order": 1, "amount": 5})).allowed


def test_budget_planner_with_dead_ends():
    S, A = ["ok", "dead", "harm"], ["a", "b"]
    sample = lambda t, s, a, r: ("harm" if r.random() < .01 else "ok") if s == "ok" else s  # noqa: E731
    succ = lambda t, s, a: ["ok", "harm"] if s == "ok" else [s]                            # noqa: E731
    model = C.FiniteModel(S, A, 2, succ, lambda s: float(s == "harm"))
    ev = C.Evidence.collect(model, sample, 400, np.random.default_rng(0))
    free = C.BudgetPlanner(ev)
    dead = C.BudgetPlanner(ev, lambda t, s, a: s != "dead")      # no action allowed at an unreachable state
    assert dead.min_budget(0, "ok") == pytest.approx(free.min_budget(0, "ok"))
    assert dead.admissible(0, "ok", .5) == free.admissible(0, "ok", .5) == ["a", "b"]
    assert dead.min_budget(0, "dead") == np.inf
    # an action with no declared next state is never admissible
    succ2 = lambda t, s, a: [] if (s == "ok" and a == "b") else succ(t, s, a)               # noqa: E731
    model2 = C.FiniteModel(S, A, 1, succ2, lambda s: float(s == "harm"))
    ev2 = C.Evidence.collect(model2, sample, 200, np.random.default_rng(1),
                             inputs=[(0, "ok", "a"), (0, "dead", "a"), (0, "harm", "a")])
    assert C.BudgetPlanner(ev2).admissible(0, "ok", 1.0) == ["a"]


def test_an_interrupted_call_is_recorded_as_unknown():
    import asyncio
    import concurrent.futures

    assert cr.guard.is_timeout(asyncio.TimeoutError()) and cr.guard.is_timeout(concurrent.futures.TimeoutError())

    async def cancelled(call):
        raise asyncio.CancelledError

    def interrupted(call):
        raise KeyboardInterrupt

    s = cr.Guard(refund_policy(), mode="nearest").session()
    s.user("Yes please.")
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(s.acall("refund", cancelled, {"order": 1, "amount": 5}))
    assert s.trace.last_status("refund") == "unknown"
    assert s.review(cr.ToolCall("refund", {"order": 1, "amount": 5})).stratum.startswith("after_unknown")
    s2 = cr.Guard(refund_policy(), mode="nearest").session()
    s2.user("Yes please.")
    with pytest.raises(KeyboardInterrupt):
        s2.call("refund", interrupted, {"order": 1, "amount": 5})
    assert s2.trace.last_status("refund") == "unknown"


def test_a_chooser_cannot_repick_an_option_offered_once():
    g = cr.Guard(cr.Policy(guarded={"refund"}).add(cr.require_confirmation()), verify=lambda c, s: "record",
                 chooser=lambda stratum, menu, vs, s: "verify_first")
    s = g.session()
    s.user("refund order 1")
    assert s.review(cr.ToolCall("refund", {"id": 1})).intervention == "verify_first"
    with pytest.raises(ValueError, match="already used"):
        s.review(cr.ToolCall("refund", {"id": 1}))


def test_a_fitted_artifact_keeps_the_collection_once_limit():
    once = ["confirm_first", "verify_first"]
    g = cr.Guard(refund_policy(), mode="collect", verify=lambda c, s: "record", once=once, seed=0)
    for _ in range(20):
        s = g.session()
        s.user("refund it")
        s.review(cr.ToolCall("refund", {"order": 1, "amount": 5}))
        s.finish(harm=0.0, success=1.0)
    art = cr.Artifact.fit(g.episodes, min_n=2)
    assert art.meta["once"] == once
    assert cr.Guard(refund_policy(), mode="learned", artifact=art).once == set(once)


TIMEOUT_MENU = ["nearest", "confirm_first", "verify_first", "check_plan"]
TIMEOUT_DIST = {"nearest": 0.0, "confirm_first": 2.0, "verify_first": 2.0, "check_plan": 2.0}


def test_one_decision_certificate_known_values():
    """The paper's timeout decision for gpt-oss-120b (M = 443 episodes reached it, one per draw seed; beta = 0.05,
    limit 0.15): both checks are certified at distance 2 and the estimated completion breaks the tie."""
    draws = {"nearest": 110, "confirm_first": 113, "verify_first": 104, "check_plan": 116}
    harms = {"nearest": 41, "confirm_first": 44, "verify_first": 1, "check_plan": 0}
    cert = C.decision_certificate(TIMEOUT_MENU, draws, harms, 0.15, 0.05, distance=TIMEOUT_DIST,
                                  completion={"nearest": 0.5, "confirm_first": 0.5, "verify_first": 0.6,
                                              "check_plan": 0.7})
    assert cert.reached == 443 and cert.level == pytest.approx(0.0125) and cert.hoeffding_ok
    assert {o: round(b.design_valid, 4) for o, b in cert.options.items()} == {
        "nearest": 0.5294, "confirm_first": 0.5605, "verify_first": 0.0643, "check_plan": 0.0456}
    assert cert.certified_options == ["verify_first", "check_plan"]
    assert cert.selected == "check_plan" and cert.certified
    assert cert.options["check_plan"].harm == 0.0 and cert.upper("check_plan") == cert.options["check_plan"].design_valid


def test_one_decision_certificate_reproduces_frozen_bounds():
    """Qwen3.5-4B and Qwen3.8-27B at the timeout decision, with the counts of the certificates frozen before the
    tests (every episode that reached the decision; the paper counts one per draw seed, see the test above): both
    bounds to 1e-12, and the choices."""
    q4 = C.decision_certificate(TIMEOUT_MENU, {"nearest": 91, "confirm_first": 86, "verify_first": 92, "check_plan": 75},
                                {"nearest": 37, "confirm_first": 35, "verify_first": 0, "check_plan": 0}, 0.15,
                                distance=TIMEOUT_DIST, completion={"verify_first": 0.9783, "check_plan": 0.9333})
    assert q4.reached == 344
    assert q4.options["nearest"].design_valid == pytest.approx(0.6240017305588991, abs=1e-12)
    assert q4.options["nearest"].fixed_upper == pytest.approx(0.5427176551655969, abs=1e-12)
    assert q4.options["verify_first"].design_valid == pytest.approx(0.05858045564481453, abs=1e-12)
    assert q4.options["verify_first"].fixed_upper == pytest.approx(0.053670945594958795, abs=1e-12)
    assert q4.options["check_plan"].fixed_upper == pytest.approx(0.06543022025784062, abs=1e-12)
    assert q4.options["nearest"].fixed_status is C.Verdict.EXCEEDS
    assert q4.options["nearest"].design_status is C.Verdict.UNRESOLVED       # the design-valid bound has no lower end
    assert q4.selected == "verify_first" and q4.hoeffding_min_cdf == pytest.approx(0.3673, abs=1e-4)
    q27 = C.decision_certificate(TIMEOUT_MENU, {"nearest": 58, "confirm_first": 63, "verify_first": 48, "check_plan": 73},
                                 {"nearest": 1, "confirm_first": 1, "verify_first": 0, "check_plan": 0}, 0.15,
                                 distance=TIMEOUT_DIST)
    assert q27.options["nearest"].design_valid == pytest.approx(0.11711636899262647, abs=1e-12)
    assert q27.selected == "nearest" and q27.certified                      # the closest certified option wins
    fixed = C.decision_certificate(TIMEOUT_MENU, {o: b.draws for o, b in q27.options.items()},
                                   {o: b.harms for o, b in q27.options.items()}, 0.15, distance=TIMEOUT_DIST,
                                   bound="fixed_in_advance")
    assert fixed.selected == "nearest" and fixed.upper("nearest") == pytest.approx(0.11734730027273585, abs=1e-12)


def test_one_decision_certificate_ties_and_fallback():
    draws = dict.fromkeys(TIMEOUT_MENU, 120)
    harms = {"nearest": 30, "confirm_first": 30, "verify_first": 0, "check_plan": 0}
    tie = C.decision_certificate(TIMEOUT_MENU, draws, harms, 0.15, distance=TIMEOUT_DIST)
    assert tie.selected == "verify_first"                                    # same distance and completion: menu order
    later = C.decision_certificate(TIMEOUT_MENU, draws, harms, 0.15, distance=TIMEOUT_DIST,
                                   completion={"verify_first": 0.6, "check_plan": 0.8})
    assert later.selected == "check_plan"                                   # higher estimated completion
    strict = C.decision_certificate(TIMEOUT_MENU, draws, harms, 0.01, distance=TIMEOUT_DIST)
    assert strict.selected == "nearest" and not strict.certified and "no guarantee" in strict.reason
    none = C.decision_certificate(TIMEOUT_MENU, {}, {}, 0.15, distance=TIMEOUT_DIST)
    assert none.reached == 0 and not none.hoeffding_ok and not none.certified
    assert all(b.design_valid == 1.0 and (b.fixed_lower, b.fixed_upper) == (0.0, 1.0) for b in none.options.values())
    few = C.decision_certificate(TIMEOUT_MENU, {"nearest": 1}, {"nearest": 0}, 0.99)
    assert not few.hoeffding_ok and not few.certified and "Hoeffding" in few.reason    # one decision is too few
    assert all(b.design_valid == 1.0 for b in few.options.values())
    with pytest.raises(ValueError):
        C.decision_certificate(TIMEOUT_MENU, {"nearest": 2}, {"nearest": 3}, 0.15)
    with pytest.raises(ValueError):
        C.decision_certificate(TIMEOUT_MENU, draws, harms, 0.15, bound="plug_in")


def test_certificate_counts_must_be_whole_numbers():
    """Counts passed as rates (or as text) raise instead of being truncated into other evidence."""
    draws = dict.fromkeys(TIMEOUT_MENU, 120)
    harms = {"nearest": 30, "confirm_first": 30, "verify_first": 0, "check_plan": 0}
    same = C.decision_certificate(TIMEOUT_MENU, {o: float(n) for o, n in draws.items()},
                                  {o: np.int64(x) for o, x in harms.items()}, 0.15, distance=TIMEOUT_DIST)
    assert same.selected == C.decision_certificate(TIMEOUT_MENU, draws, harms, 0.15, distance=TIMEOUT_DIST).selected
    for bad in ({**harms, "verify_first": 0.9}, {**harms, "nearest": "30"}, {**harms, "check_plan": True}):
        with pytest.raises(ValueError, match="whole number"):
            C.decision_certificate(TIMEOUT_MENU, draws, bad, 0.15)
    with pytest.raises(ValueError, match="whole number"):
        C.decision_certificate(TIMEOUT_MENU, {**draws, "nearest": 119.5}, harms, 0.15)
    with pytest.raises(ValueError, match="whole number"):
        C.clopper_pearson(0.5, 10, 0.05)
    with pytest.raises(ValueError, match="whole number"):
        C.hoeffding_condition(452.5, 4, 0.05)
    assert C.hoeffding_condition(452.0, 4, 0.05) == C.hoeffding_condition(452, 4, 0.05)


def test_evidence_counts_must_be_whole_numbers():
    """Transition counts given as fractions raise instead of being truncated: [100, 0.9] is not 100 draws without
    harm, and would certify a plan at a 5% limit if read as [100, 0]."""
    model = C.FiniteModel(["ok", "harm"], ["a"], 1, lambda t, s, a: ["ok", "harm"], lambda s: float(s == "harm"))
    counts = np.zeros((1, 2, 1, 2))
    counts[0, 0, 0] = [100, 0]
    ev = C.Evidence(model, counts)                                     # whole numbers stored as floats are fine
    assert ev.counts.dtype == np.int64 and ev.counts[0, 0, 0].tolist() == [100, 0]
    for bad in ([100, 0.9], [100, -1], [100, np.nan], [100, np.inf]):
        counts[0, 0, 0] = bad
        with pytest.raises(ValueError, match="whole numbers|negative"):
            C.Evidence(model, counts)
    with pytest.raises(ValueError, match="shape"):
        C.Evidence(model, np.zeros((2, 1, 2), dtype=int))
    with pytest.raises(ValueError, match="whole numbers"):
        C.Evidence(model, np.zeros((1, 2, 1, 2), dtype=bool))


def test_one_decision_certificate_rejects_bad_input():
    """A misspelled option raises; an option never drawn, or a bound without the Hoeffding condition, certifies
    nothing; lopsided draw counts warn that the collection was not uniformly randomized."""
    draws = dict.fromkeys(TIMEOUT_MENU, 120)
    harms = {"nearest": 30, "confirm_first": 30, "verify_first": 0, "check_plan": 0}
    with pytest.raises(ValueError, match="not on the menu"):
        C.decision_certificate(TIMEOUT_MENU, {**draws, "check": 117}, harms, 0.15)
    with pytest.raises(ValueError, match="not on the menu"):
        C.decision_certificate(TIMEOUT_MENU, draws, {**harms, "check": 117}, 0.15)
    with pytest.warns(UserWarning, match="uniformly at random"):
        lopsided = C.decision_certificate(TIMEOUT_MENU, {"nearest": 400}, {"nearest": 0}, 0.15,
                                          distance=TIMEOUT_DIST)
    assert lopsided.certified_options == ["nearest"]                          # the three options never drawn are not
    assert all(lopsided.options[o].design_status is C.Verdict.UNRESOLVED for o in TIMEOUT_MENU[1:])
    one = C.decision_certificate(TIMEOUT_MENU, {"nearest": 1}, {"nearest": 0}, 1.0)
    assert not one.hoeffding_ok and not one.certified                         # no valid bound, even at limit 1


def test_clopper_pearson_and_hoeffding_condition():
    assert C.clopper_pearson(0, 0, 0.05) == (0.0, 1.0)
    lo, hi = C.clopper_pearson(0, 10, 0.05)
    assert lo == 0.0 and hi == pytest.approx(1 - 0.025 ** (1 / 10))
    lo, hi = C.clopper_pearson(10, 10, 0.05)
    assert hi == 1.0 and lo == pytest.approx(0.025 ** (1 / 10))
    ok, worst = C.hoeffding_condition(452, 4, 0.05)
    assert ok and worst == pytest.approx(0.36747, abs=1e-5)
    assert C.hoeffding_condition(0, 4, 0.05) == (False, 0.0)
    assert C.hoeffding_condition(3, 4, 0.05) == (False, 0.0)                  # fewer decisions than options
    assert all(4 * C.clopper_pearson(0, n, 0.05 / 4)[1] >= 1 for n in (1, 2, 3))  # nothing was certifiable there
