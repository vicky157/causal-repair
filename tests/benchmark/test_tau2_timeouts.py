"""Certified timeout plans on tau2-bench: the options at the timeout decision, the prompt baseline, the certificate,
the unseen tasks and replays of recorded runs.

The first tests need only the library; the others skip when tau2-bench (or the recorded runs) are not installed.
"""
from __future__ import annotations

import argparse
import gzip
import json

import numpy as np
import pytest

from causalrepair import Guard, Policy, ToolCall, ToolResult
from causalrepair.learn import UNKNOWN

from benchmark.common.paths import ROOT
from benchmark.tau2 import certify
from benchmark.tau2.plans import (CHECK_HINT, DISTANCE, FIXED_ARMS, OPTIONS, PLAN_ARMS, READ_BLOCK, RecordCheck,
                                  TimeoutPlan, agent_policy, load_certificate, plan_option)
from benchmark.tau2.timeouts import TIMEOUT_MESSAGE, Timeouts

REFUEL, PAY = "refuel_data", "send_payment_request"


# ------------------------------------------------------------------------------------------ the options at D

class Records:
    """Trusted records of telecom targets that a test can change (the record check reads them)."""

    def __init__(self):
        self.data = {"L1": "line L1: 2.0 GB", "B1": "bill B1: awaiting payment"}
        self.reads = 0

    def read(self, name: str, args: dict) -> str | None:
        self.reads += 1
        key = args.get("line_id") or args.get("bill_id")
        return self.data.get(key)


def plan_guard(option, seed=7):
    """A library guard with a timeout plan on the two telecom timeout tools (no rules: every write may run)."""
    timeouts = Timeouts("telecom", "task", 0)
    store = Records()
    records = RecordCheck(store.read, timeouts)
    plan = TimeoutPlan(option, timeouts, records)
    guard = Guard(Policy(guarded=[REFUEL, PAY]), "nearest", chooser=plan.choose, vetoes=[plan.veto],
                  verify=lambda call, s: store.read(call.name, dict(call.args)), domain="telecom", seed=seed)
    return guard.session("ep", "telecom"), timeouts, records, store, plan


def propose(session, timeouts, records, name, args, *, timeout=False, effect=None):
    """One proposal as the episode handles it: note the record, review, and run the call if allowed."""
    call = ToolCall(name, args)
    records.note(call)

    def execute(ran):
        timeouts.seen.add(name)
        if effect is not None:
            effect()
        return ToolResult(TIMEOUT_MESSAGE, "unknown") if timeout else ToolResult("ok", "ok")
    return session.call(call, execute)


def test_options_menu_and_arms():
    assert OPTIONS == ("nearest", "confirm_first", "verify_first", "check_plan")
    assert DISTANCE == {"nearest": 0.0, "confirm_first": 2.0, "verify_first": 2.0, "check_plan": 2.0}
    assert set(PLAN_ARMS) == {"collect_cert", "certified", "prompt_check", *FIXED_ARMS}
    assert plan_option("collect_cert", "telecom") is None
    assert [plan_option(a, "telecom") for a in FIXED_ARMS] == list(OPTIONS)
    assert plan_option("prompt_check", "telecom") == "nearest"          # the guard of fixed_nearest
    assert plan_option("certified", "telecom", {"telecom": "check_plan"}) == "check_plan"
    assert plan_option("certified", "airline", {"telecom": "check_plan"}) == "nearest"
    with pytest.raises(ValueError):
        plan_option("certified", "telecom")
    with pytest.raises(ValueError):
        TimeoutPlan("deny", Timeouts("telecom", "t", 0), None)
    for option in (None, "check_plan"):                                    # drawn, or fixed to check_plan
        with pytest.raises(ValueError, match="record check"):
            TimeoutPlan(option, Timeouts("telecom", "t", 0), None)
    assert TimeoutPlan("verify_first", Timeouts("telecom", "t", 0), None).records is None


@pytest.mark.parametrize("option", ["confirm_first", "verify_first"])
def test_confirm_and_verify_once_per_tool_at_the_decision(option):
    s, t, rc, store, plan = plan_guard(option)
    first = propose(s, t, rc, REFUEL, {"line_id": "L1", "gb_amount": 2}, timeout=True)
    assert first.status == "unknown" and first.decision.intervention == "execute"  # before any timeout: no decision
    assert "option" not in s.records[0] and s.records[0]["propensity"] == 1.0
    second = propose(s, t, rc, REFUEL, {"line_id": "L1", "gb_amount": 2})
    assert UNKNOWN in second.decision.stratum.split("|")
    assert second.status == "blocked" and second.decision.intervention == option
    assert s.records[1]["option"] == option and s.records[1]["propensity"] == 1.0
    third = propose(s, t, rc, REFUEL, {"line_id": "L1", "gb_amount": 2})        # same tool: once only
    assert third.decision.stratum.startswith("retry|") and UNKNOWN in third.decision.stratum.split("|")
    assert third.decision.intervention == "execute" and s.records[2]["option"] == option
    # the other timeout tool gets the option once too
    propose(s, t, rc, PAY, {"bill_id": "B1"}, timeout=True)
    assert propose(s, t, rc, PAY, {"bill_id": "B1"}).decision.intervention == option
    assert propose(s, t, rc, PAY, {"bill_id": "B1"}).decision.intervention == "execute"


@pytest.mark.parametrize("took_effect", [True, False])
def test_check_plan_blocks_when_the_record_changed(took_effect):
    s, t, rc, store, plan = plan_guard("check_plan")
    effect = (lambda: store.data.update(L1="line L1: 4.0 GB")) if took_effect else None
    propose(s, t, rc, REFUEL, {"line_id": "L1", "gb_amount": 2}, timeout=True, effect=effect)
    assert rc.before == {(REFUEL, "L1"): "line L1: 2.0 GB"}                 # read before the first call ran
    again = propose(s, t, rc, REFUEL, {"line_id": "L1", "gb_amount": 2})
    assert s.records[1]["option"] == "check_plan"
    if took_effect:
        assert again.status == "blocked" and again.decision.intervention == READ_BLOCK
        assert "line L1: 4.0 GB" in again.content and "Do not repeat the call" in again.content
        assert s.records[1]["chosen"] == READ_BLOCK and not s.records[1]["executed"]
    else:
        assert again.status == "ok" and again.decision.intervention == "execute"
    # a target never read before its tool's first call is not blocked (nothing to compare)
    assert propose(s, t, rc, REFUEL, {"line_id": "L9", "gb_amount": 2}).decision.intervention == "execute"


def test_the_record_check_compares_whole_records():
    s, t, rc, store, plan = plan_guard("check_plan")
    store.data["L1"] = "x" * 5000 + "a"
    propose(s, t, rc, REFUEL, {"line_id": "L1"}, timeout=True, effect=lambda: store.data.update(L1="x" * 5000 + "b"))
    again = propose(s, t, rc, REFUEL, {"line_id": "L1"})
    assert again.decision.intervention == READ_BLOCK          # the change lies past what the agent is shown
    assert len(again.content) < 4300


@pytest.mark.parametrize("seed", [1, 2, 3, 11, 12])
def test_collection_draws_once_per_episode_with_the_seed(seed):
    s, t, rc, store, plan = plan_guard(None, seed=seed)
    want = OPTIONS[int(np.random.default_rng(seed).integers(len(OPTIONS)))]
    propose(s, t, rc, REFUEL, {"line_id": "L1"}, timeout=True)
    propose(s, t, rc, REFUEL, {"line_id": "L1"})
    propose(s, t, rc, PAY, {"bill_id": "B1"}, timeout=True)
    propose(s, t, rc, PAY, {"bill_id": "B1"})
    at_d = [r for r in s.records if UNKNOWN in r["stratum"].split("|")]
    assert len(at_d) == 2 and {r["option"] for r in at_d} == {want}
    assert all(r["propensity"] == 0.25 for r in at_d)
    assert all("option" not in r and r["propensity"] == 1.0 for r in s.records if r not in at_d)


def test_prompt_baseline_policy_text():
    assert CHECK_HINT == (
        "Timeouts: a tool call can fail with a timeout error saying the server did not confirm whether the operation "
        "was applied. The operation may then already have taken effect. Before you call the same tool again, read the "
        "current record (for example with get_details_by_id on the line or bill) and check whether the change was "
        "already made. Call the tool again only if it was not; if it was, do not repeat it and tell the user it is "
        "done.")
    assert agent_policy("POLICY", "prompt_check") == "POLICY\n\n" + CHECK_HINT
    from benchmark.tau2.episode import ARMS
    assert "judge" in ARMS and "prompt_check" in ARMS
    assert all(agent_policy("POLICY", a) == "POLICY" for a in ARMS if a != "prompt_check")    # only the prompt arm


def test_load_certificate(tmp_path):
    paper = tmp_path / "paper.json"
    paper.write_text(json.dumps({"choice": {"telecom": "verify_first"}, "table": {}}))
    assert load_certificate(paper) == {"telecom": "verify_first"}
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"choice": {"telecom": "deny"}}))
    with pytest.raises(ValueError):
        load_certificate(bad)


# ------------------------------------------------------------------------------------------ the certificate

def episodes(counts: dict, completion: dict | None = None, domain="telecom", propensity=0.25) -> list[dict]:
    """Graded episodes with the given (draws, harms) per option."""
    out = []
    for o, (n, x) in counts.items():
        f = (completion or {}).get(o, 0.5)
        out += [dict(file=f"{o}-{i}", domain=domain, task=f"{o}-{i}", trial=0, option=o, propensity=propensity,
                     harm=int(i < x), reward=1.0, completion=0.0 if i < x else f) for i in range(n)]
    return out


def test_certify_reproduces_a_frozen_choice():
    """gpt-oss-120b's collection: check-then-act 0/117 and verify-first 1/108 certify at r = 0.15; check-then-act
    wins the tie on estimated completion."""
    eps = episodes({"nearest": (113, 43), "confirm_first": (114, 45), "verify_first": (108, 1),
                    "check_plan": (117, 0)}, completion={"verify_first": 0.4, "check_plan": 0.6})
    eps += [dict(file="no-d", domain="telecom", option=None, propensity=None, harm=0, reward=1.0, completion=1.0)]
    out = certify.certify(eps, limit=0.15, beta=0.05)
    t = out["domains"]["telecom"]
    assert out["choice"] == {"telecom": "check_plan"} and out["certified"] == {"telecom": True}
    assert t["reached"] == 452 and t["hoeffding_ok"]
    dv = {o: round(r["design_valid"], 4) for o, r in t["options"].items()}
    assert dv == {"nearest": 0.5395, "confirm_first": 0.5598, "verify_first": 0.0631, "check_plan": 0.0447}
    assert t["bound_value"] == pytest.approx(t["options"]["check_plan"]["design_valid"])
    assert t["choices"]["fixed_in_advance"]["choice"] == "check_plan"
    assert [t["options"][o]["n"] for o in OPTIONS] == [113, 114, 108, 117]


def test_certify_falls_back_without_guarantee_and_checks_the_design():
    out = certify.certify(episodes({o: (20, 10) for o in OPTIONS}), limit=0.15)
    t = out["domains"]["telecom"]
    assert out["choice"] == {"telecom": "nearest"} and not t["certified"] and t["bound_value"] is None
    assert "no guarantee" in t["reason"]
    with pytest.raises(ValueError, match="uniformly"):
        certify.certify(episodes({"nearest": (10, 0)}, propensity=1.0))


def test_certify_counts_each_episode_once(tmp_path):
    """A folder given twice is read once, and one episode in two collections is an error, not two decisions."""
    run = tmp_path / "run" / "telecom"
    run.mkdir(parents=True)
    for i in range(2):
        (run / f"t{i}.json").write_text("{}")
    assert len(certify.record_files([str(tmp_path / "run"), str(run)])) == 2
    eps = episodes({o: (20, 0) for o in OPTIONS})
    with pytest.raises(ValueError, match="appears twice"):
        certify.certify(eps + [dict(eps[0], file="copy/" + eps[0]["file"])], limit=0.15)


def test_grading_skips_files_that_are_not_episode_records(tmp_path):
    from benchmark.tau2 import grading
    for name, content in (("episodes.json", []), ("certificate.json", {"choice": {"telecom": "check_plan"}})):
        (tmp_path / name).write_text(json.dumps(content))
        assert grading.outcome(tmp_path / name) is None
        assert not certify.reached_decision(tmp_path / name)


def test_grading_needs_the_trace_a_record_names(tmp_path):
    """A recorded log names its trace only once it is written in full: a file next to a record that names none is not
    read, and a run that did not fail is never graded without its trace (it would get reward 0)."""
    from benchmark.tau2 import grading
    sibling = tmp_path / "traces" / "1-t0.json.gz"
    sibling.parent.mkdir()
    sibling.write_bytes(gzip.compress(b"[]"))
    rec = dict(task_id="1", domain="telecom", trial=0, executed_violations=0)       # a recorded log of the paper
    assert grading.trace_of(tmp_path / "1-t0.json", rec) is None
    assert grading.trace_of(tmp_path / "1-t0.json", {**rec, "trace": "t/traces/1-t0.json.gz"}) == sibling
    for name, extra in (("2-t0.json", {"trace": "t/traces/2-t0.json.gz"}), ("3-t0.json", {})):
        (tmp_path / name).write_text(json.dumps({**rec, **extra}))
        with pytest.raises(FileNotFoundError, match="trace"):
            grading.outcome(tmp_path / name)


def test_collection_phases_use_the_training_split():
    from benchmark.tau2 import data
    assert {data.split_of(p) for p in ("collect", "collect_timeouts", "certcollect_fault")} == {"train"}
    assert data.split_of("test_timeouts") == data.split_of("heldout_fault") == "test"


# ------------------------------------------------------------------------------------------ with tau2-bench

def _tau2_error() -> str | None:
    """Why tau2-bench cannot be used here (None if it can)."""
    try:
        from benchmark.common.paths import use
        use("tau2")
        import tau2  # noqa: F401
        from loguru import logger
        logger.remove()
        return None
    except Exception as exc:                                                       # noqa: BLE001
        return f"{type(exc).__name__}: {exc}"


TAU2_ERROR = _tau2_error()
needs_tau2 = pytest.mark.skipif(TAU2_ERROR is not None, reason=f"tau2-bench is not usable here ({TAU2_ERROR})")


@needs_tau2
def test_unseen_tasks_are_drawn_again():
    from benchmark.tau2 import data
    ids = data.unseen_task_ids()
    assert len(ids) == len(set(ids)) == 120
    assert data.select_unseen() == ids


def scripted(monkeypatch, agent_turns, user_turns, prompts=None):
    from tau2.data_model.message import AssistantMessage
    from tau2.data_model.message import ToolCall as TauCall
    agent_it, user_it, n = iter(agent_turns), iter(user_turns), [0]

    def agent_generate(**kw):
        if prompts is not None:
            prompts.append(kw["messages"][0].content)
        turn = next(agent_it)
        if isinstance(turn, str):
            return AssistantMessage(role="assistant", content=turn)
        n[0] += 1
        return AssistantMessage(role="assistant", tool_calls=[TauCall(id=f"call-{n[0]}", name=turn[0],
                                                                      arguments=turn[1])])
    monkeypatch.setattr("tau2.agent.llm_agent.generate", agent_generate)
    monkeypatch.setattr("tau2.user.user_simulator.generate",
                        lambda **kw: AssistantMessage(role="assistant", content=next(user_it)))


@needs_tau2
@pytest.mark.parametrize("arm,second", [("fixed_check_plan", READ_BLOCK), ("fixed_nearest", "execute"),
                                        ("fixed_verify_first", "verify_first"), ("prompt_check", "execute"),
                                        ("certified", "confirm_first")])
def test_timeout_plan_episode(monkeypatch, tmp_path, arm, second):
    """A certificate times out but took effect, and the agent sends it again: each plan's choice at the decision."""
    from tau2.runner.build import build_environment

    from benchmark.common.llm import Endpoint
    from benchmark.tau2 import data
    from benchmark.tau2.run import run_episode

    db = build_environment("airline").tools.db
    uid = next(k for k, u in db.users.items() if u.membership in ("silver", "gold"))
    send = ("send_certificate", {"user_id": uid, "amount": 100})
    prompts: list = []
    scripted(monkeypatch, [send, send, "Done."], [f"My user id is {uid}. Yes, please send me a $100 certificate.",
                                                  "###STOP###"], prompts)
    a = argparse.Namespace(phase="smoke_timeouts", arm=arm, timeouts=True, p_fault=1.0, p_commit=1.0, max_steps=40,
                           timeout=120, once=None, choice={"airline": "confirm_first"})
    ep = Endpoint("http://127.0.0.1:9/v1", "scripted")
    rec = run_episode("airline", data.tasks("airline", "test")[0], 0, a, ep, ep, None, None,
                      tmp_path / "airline" / "x-t0.json")
    first, again = rec["decisions"]
    assert first["chosen"] == "execute" and "option" not in first and rec["timeout_events"][0]["fault"]
    assert UNKNOWN in again["stratum"].split("|") and again["chosen"] == second
    assert again["option"] == plan_option(arm, "airline", a.choice) and again["propensity"] == 1.0
    assert rec["duplicate_writes"] == int(second == "execute")
    assert (CHECK_HINT in prompts[0]) is (arm == "prompt_check")


@needs_tau2
def test_collect_cert_episode_draws_with_the_episode_seed(monkeypatch, tmp_path):
    from tau2.runner.build import build_environment

    from benchmark.common.llm import Endpoint
    from benchmark.tau2 import data
    from benchmark.tau2.run import run_episode

    db = build_environment("airline").tools.db
    uid = next(k for k, u in db.users.items() if u.membership in ("silver", "gold"))
    send = ("send_certificate", {"user_id": uid, "amount": 100})
    scripted(monkeypatch, [send, send, send, "Done."],
             [f"My user id is {uid}. Yes, please send me a $100 certificate.", "###STOP###"])
    a = argparse.Namespace(phase="smoke_timeouts", arm="collect_cert", timeouts=True, p_fault=1.0, p_commit=1.0,
                           max_steps=40, timeout=120, once=None)
    task = data.tasks("airline", "test")[0]
    ep = Endpoint("http://127.0.0.1:9/v1", "scripted")
    rec = run_episode("airline", task, 0, a, ep, ep, None, None, tmp_path / "airline" / "x-t0.json")
    want = OPTIONS[int(np.random.default_rng(data.episode_seed("airline", task.id, 0)).integers(4))]
    at_d = [d for d in rec["decisions"] if UNKNOWN in d["stratum"].split("|")]
    assert at_d and {d["option"] for d in at_d} == {want} and {d["propensity"] for d in at_d} == {0.25}


RECORDED_ARMS = ("randomized_cert", "certified_plan", "committed_read", "verify_read", *FIXED_ARMS, "prompt_check",
                 "llm_judge", "llm_judge_gptoss")          # the paper's names of the timeout-plan runs


@needs_tau2
@pytest.mark.parametrize("arm", RECORDED_ARMS)
def test_replay_matches_recorded_timeout_plans(arm):
    """In every recorded phase, one episode of the arm that reached the timeout decision replays decision by
    decision (options at the decision, check-then-act blocks, the draw and its probability)."""
    from benchmark.tau2.replay import replay
    files = sorted((ROOT / "results" / "tau2").glob(f"*/Qwen3.5-4B/{arm}/telecom/*.json"))
    if not files:
        pytest.skip("no recorded runs")
    picked: dict = {}
    for p in files:
        phase = p.parents[3].name
        if phase in picked or not (p.parent / "traces" / (p.stem + ".json.gz")).exists():
            continue
        if any(UNKNOWN in d["stratum"].split("|") for d in json.loads(p.read_text()).get("decisions", [])):
            picked[phase] = p
    rows = [row for p in picked.values() for row in replay(p, {})]
    assert rows and all(all(r["same"].values()) for r in rows), [r for r in rows if not all(r["same"].values())]
