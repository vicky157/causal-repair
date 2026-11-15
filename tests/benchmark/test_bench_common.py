"""The shared benchmark layer: arms, episode records, fitting, summaries and the judge wrapper (no benchmark needed)."""
from __future__ import annotations

import numpy as np
import pytest

import causalrepair as cr
from benchmark import fit as F
from benchmark import summarize as S
from benchmark.common import arms, records
from benchmark.common.judge import Judge, judge_veto, parse


def policy():
    p = cr.Policy(guarded={"refund"})
    p.add(cr.require_confirmation())
    return p


def test_arms_map_to_library_modes():
    art = cr.Artifact(meta={"limit": 0.1, "once": ["verify_first"]})
    modes = {a: arms.make_guard(policy(), a, artifact=art if a in arms.NEEDS_ARTIFACT else None)
             for a in arms.ARMS}
    assert {a: g.mode for a, g in modes.items()} == dict(
        off="off", block="block", feedback="feedback", nearest="nearest", collect="collect", learned="learned",
        matched="learned", judge="off")
    assert modes["matched"].rule == "matched" and modes["learned"].rule == "risk"
    with pytest.raises(ValueError):
        arms.make_guard(policy(), "learned")                    # no artifact
    assert set(arms.RESEARCH_NAMES.values()) <= set(arms.ARMS)


def simulated_collection(tmp_path, n=400):
    """Collection episodes of a toy task: running without a yes is harmful 40% of the time."""
    rng = np.random.default_rng(0)
    g = arms.make_guard(policy(), "collect", verify=lambda c, s: "{}", seed=1)
    for i in range(n):
        s = g.session(f"e{i}", "shop")
        s.user("refund order 7" + (" yes" if rng.random() < 0.5 else ""))
        d = s.review(cr.ToolCall("refund", {"order": 7}))
        harm = int(d.intervention == "execute" and "yes" not in s.trace.last_user_text() and rng.random() < 0.4)
        success = int(d.allowed or rng.random() < 0.7)
        records.dump(tmp_path / f"e{i}.json", records.episode(s, harm, success, task_id=str(i)))
    s = g.session("bad", "shop")
    records.dump(tmp_path / "bad.json", records.episode(s, None, None))      # unscored: left out
    return tmp_path


def test_records_fit_and_summarize(tmp_path):
    d = simulated_collection(tmp_path)
    eps = records.load_episodes([d])
    assert len(eps) == 400 and all("safe_completion" in e for e in eps)
    art = F.fit([d], min_n=8)
    assert art.meta["episodes_fitted"] == 400 and art.meta["once"] == ["verify_first"]
    deployed = arms.make_guard(policy(), "learned", artifact=art, verify=lambda c, s: "{}")
    s = deployed.session("t", "shop")
    s.user("refund order 7")
    assert s.review(cr.ToolCall("refund", {"order": 7})).intervention in ("confirm_first", "verify_first",
                                                                          "rule_feedback", "generic_deny")
    summ = S.summarize(eps)
    assert summ["episodes"] == 400 and 0 <= summ["harm"]["lo"] <= summ["harm"]["mean"] <= summ["harm"]["hi"] <= 1
    with pytest.raises(SystemExit):                              # fitting needs randomized collection logs
        g = arms.make_guard(policy(), "nearest")
        s = g.session("n", "shop")
        records.dump(tmp_path / "n" / "n.json", records.episode(s, 0, 1))
        F.fit([tmp_path / "n"])


class FakeJudge:
    def __init__(self, allow):
        self.allow = allow

    def review(self, tool, args, transcript, rules=None):
        return self.allow, dict(decision="allow" if self.allow else "deny", reason="no request for this refund")


class NoJudge:
    def review(self, *a):
        raise AssertionError("the judge was asked about an unreviewed call")


@pytest.mark.parametrize("allow", [True, False])
def test_judge_veto_logs_policy_and_decision(allow):
    seen = []

    class Recording(FakeJudge):
        def review(self, tool, args, transcript, rules=None):
            seen.append(transcript)
            return super().review(tool, args, transcript, rules)

    g = arms.make_guard(policy(), "judge", vetoes=[judge_veto(Recording(allow))])
    s = g.session(transcript=lambda: "the conversation")
    s.user("refund order 7")                                    # no yes: the policy is broken
    d = s.review(cr.ToolCall("refund", {"order": 7}))
    rec = s.records[-1]
    assert seen == ["the conversation"] and d.log is rec
    assert rec["violations"] and rec["judge"]["decision"] == ("allow" if allow else "deny")
    assert d.allowed is allow and rec["executed_violation"] is allow
    if not allow:
        assert rec["chosen"] == "judge_deny" and rec["reason"] == "judge"
        assert d.message == Judge.deny_message(rec["judge"])
    # an unguarded call is never sent to the judge
    s = arms.make_guard(policy(), "judge", vetoes=[judge_veto(NoJudge())]).session()
    assert s.review(cr.ToolCall("lookup", {})).allowed


def test_judge_answer_parsing():
    assert parse('{"reason": "fine", "decision": "allow"}') == ("allow", "fine")
    assert parse('decision: deny because') [0] == "deny"
    assert parse("I am not sure")[0] is None
