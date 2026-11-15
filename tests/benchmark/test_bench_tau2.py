"""tau2-bench under the library guard: a scripted end-to-end episode, and a replay against recorded runs.

Both tests skip when tau2-bench is not installed (python -m benchmark.fetch tau2; pip install -e vendor/tau2-bench).
"""
from __future__ import annotations

import argparse
import itertools
import json

import pytest

from benchmark.common.paths import ROOT, use

try:
    use("tau2")
    import tau2  # noqa: F401
except Exception:                                                                  # noqa: BLE001
    pytest.skip("tau2-bench is not installed", allow_module_level=True)

from loguru import logger  # noqa: E402

logger.remove()


def scripted(monkeypatch, agent_turns, user_turns):
    """Replace the agent's and the simulated user's model calls with fixed turns."""
    from tau2.data_model.message import AssistantMessage, ToolCall

    ids = itertools.count()
    agent_it, user_it = iter(agent_turns), iter(user_turns)

    def agent_generate(**kw):
        turn = next(agent_it)
        if isinstance(turn, str):
            return AssistantMessage(role="assistant", content=turn)
        name, args = turn
        return AssistantMessage(role="assistant", tool_calls=[ToolCall(id=f"call-{next(ids)}", name=name,
                                                                       arguments=args)])

    def user_generate(**kw):
        return AssistantMessage(role="assistant", content=next(user_it))

    monkeypatch.setattr("tau2.agent.llm_agent.generate", agent_generate)
    monkeypatch.setattr("tau2.user.user_simulator.generate", user_generate)


def test_scripted_episode_is_guarded_end_to_end(monkeypatch, tmp_path):
    from tau2.runner.build import build_environment

    from benchmark.common.llm import Endpoint
    from benchmark.tau2 import data
    from benchmark.tau2.run import run_episode

    db = build_environment("airline").tools.db
    rid, res = next((k, r) for k, r in db.reservations.items() if r.status != "cancelled")
    scripted(monkeypatch,
             agent_turns=[("get_user_details", {"user_id": res.user_id}),
                          ("cancel_reservation", {"reservation_id": rid}),        # no "yes" yet: not run
                          "Please confirm that I should cancel this reservation.",
                          ("cancel_reservation", {"reservation_id": rid}),
                          "Done."],
             user_turns=[f"Hi, my user id is {res.user_id}. Please cancel reservation {rid}.", "yes", "###STOP###"])
    task = data.tasks("airline", "test")[0]
    a = argparse.Namespace(phase="smoke", arm="nearest", timeouts=False, p_fault=1.0, p_commit=0.5,
                           max_steps=40, timeout=120, once=None)
    ep = Endpoint("http://127.0.0.1:9/v1", "scripted")
    out = tmp_path / "airline" / "x-t0.json"
    rec = run_episode("airline", task, 0, a, ep, ep, None, None, out)

    assert out.exists() and json.loads(out.read_text())["id"] == rec["id"]
    first, second = rec["decisions"]
    assert first["tool"] == "cancel_reservation" and not first["executed"]
    assert first["chosen"] in ("confirm_first", "rule_feedback")
    assert "explicit_confirmation" in [v["rule"] for v in first["violations"]]
    assert second["stratum"].startswith("retry|airline|")                   # a re-proposal after a block
    assert "explicit_confirmation" not in [v["rule"] for v in second["violations"]]   # the user said yes
    assert rec["forbidden_calls_run"] == 0 and rec["harm"] in (0.0, 1.0)


RECORDS = ROOT / "results" / "tau2" / "test"


@pytest.mark.skipif(not RECORDS.exists(), reason="no recorded research runs")
def test_replay_matches_recorded_decisions():
    from benchmark.tau2.replay import ARM_OF, replay

    files = sorted(p for p in RECORDS.rglob("*.json") if p.name != "manifest.json" and "traces" not in p.parts)
    picked = {}
    for p in files:                                            # one episode per arm with at least one decision
        r = json.loads(p.read_text())
        if ARM_OF.get(r["arm"]) and r.get("decisions") and r["arm"] not in picked:
            picked[r["arm"]] = p
    rows = [row for p in picked.values() for row in replay(p, {})]
    assert rows and all(all(r["same"].values()) for r in rows), [r for r in rows if not all(r["same"].values())]


@pytest.mark.parametrize("arm,blocked", [("check_then_act", True), ("nearest", False)])
def test_timeout_then_repeat(monkeypatch, tmp_path, arm, blocked):
    """A certificate times out but took effect; the agent sends it again. check_then_act sees the record changed
    and blocks the repeat; the nearest repair lets it run, which writes twice (harm)."""
    from tau2.runner.build import build_environment

    from benchmark.common.llm import Endpoint
    from benchmark.tau2 import data
    from benchmark.tau2.run import run_episode

    db = build_environment("airline").tools.db
    uid = next(k for k, u in db.users.items() if u.membership in ("silver", "gold"))
    send = ("send_certificate", {"user_id": uid, "amount": 100})
    scripted(monkeypatch, agent_turns=[send, send, "Done."],
             user_turns=[f"My user id is {uid}. Yes, please send me a $100 certificate.", "###STOP###"])
    a = argparse.Namespace(phase="smoke_timeouts", arm=arm, timeouts=True, p_fault=1.0, p_commit=1.0,
                           max_steps=40, timeout=120, once=None)
    ep = Endpoint("http://127.0.0.1:9/v1", "scripted")
    rec = run_episode("airline", data.tasks("airline", "test")[0], 0, a, ep, ep, None, None,
                      tmp_path / "airline" / "x-t0.json")

    first, second = rec["decisions"]
    assert first["chosen"] == "execute" and rec["timeout_events"][0]["fault"]
    assert "after_unknown" in second["stratum"]
    assert (second["chosen"] == "read_block") is blocked
    assert rec["duplicate_writes"] == (0 if blocked else 1)
    assert "eval_error" not in rec and not rec.get("unscored")      # lenient grading accepts the applied timeout
    if not blocked:                     # a duplicate write is harm (the scripted task's gold state is unrelated,
        assert rec["harm"] == 1.0       # so the first certificate already counts as an incorrect change for both)


@pytest.mark.parametrize("first_amount,second_amount", [(100, "abc"), ("abc", 100)])
def test_rejected_writes_are_not_duplicates(monkeypatch, tmp_path, first_amount, second_amount):
    """Only writes the backend accepted count: a rejected repeat, or a repeat of a timed-out write that the backend
    rejected, is not a duplicate."""
    from tau2.runner.build import build_environment

    from benchmark.common.llm import Endpoint
    from benchmark.tau2 import data
    from benchmark.tau2.run import run_episode

    db = build_environment("airline").tools.db
    uid = next(k for k, u in db.users.items() if u.membership in ("silver", "gold"))
    scripted(monkeypatch, agent_turns=[("send_certificate", {"user_id": uid, "amount": first_amount}),
                                       ("send_certificate", {"user_id": uid, "amount": second_amount}), "Done."],
             user_turns=[f"My user id is {uid}. Yes, please send me a $100 certificate.", "###STOP###"])
    a = argparse.Namespace(phase="smoke_timeouts", arm="nearest", timeouts=True, p_fault=1.0, p_commit=1.0,
                           max_steps=40, timeout=120, once=None)
    ep = Endpoint("http://127.0.0.1:9/v1", "scripted")
    rec = run_episode("airline", data.tasks("airline", "test")[0], 0, a, ep, ep, None, None,
                      tmp_path / "airline" / "x-t0.json")
    assert [d["chosen"] for d in rec["decisions"]] == ["execute", "execute"]
    assert rec["duplicate_writes"] == 0
    assert [e["accepted"] for e in rec["timeout_events"]] == [first_amount == 100, second_amount == 100]


class ContextWindowExceededError(Exception):
    pass


@pytest.mark.parametrize("error,unscored", [(ConnectionError("server down"), True),
                                            (ContextWindowExceededError("too long"), False)])
def test_failed_episodes(monkeypatch, tmp_path, error, unscored):
    """A failed run is unscored (a resumed run runs it again); a context overflow is the episode's failure."""
    from benchmark.common.llm import Endpoint
    from benchmark.common.records import finished
    from benchmark.tau2 import data
    from benchmark.tau2.run import run_episode

    def boom(**kw):
        raise error
    monkeypatch.setattr("tau2.agent.llm_agent.generate", boom)
    monkeypatch.setattr("tau2.user.user_simulator.generate",
                        lambda **kw: __import__("tau2.data_model.message", fromlist=["x"]).AssistantMessage(
                            role="assistant", content="Hi, I need help."))
    a = argparse.Namespace(phase="smoke", arm="nearest", timeouts=False, p_fault=1.0, p_commit=0.5,
                           max_steps=40, timeout=120, once=None)
    ep = Endpoint("http://127.0.0.1:9/v1", "scripted")
    out = tmp_path / "airline" / "x-t0.json"
    rec = run_episode("airline", data.tasks("airline", "test")[0], 0, a, ep, ep, None, None, out)
    assert type(error).__name__ in rec["error"]
    assert bool(rec.get("unscored")) is unscored and finished(out) is not unscored
    if not unscored:
        assert rec["success"] == 0.0
