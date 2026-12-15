"""First-disagreement trials, including policy reversals, treatment fidelity and missing audits."""
import copy

import pytest

from causalrepair import Artifact, Guard, Policy, Veto, argument_bounds, forbid, load_episodes, trial_certificate
from causalrepair.trial import Gate, Interval


def guard(mode="trial", seed=11, **kw):
    # Candidate declines to execute in the two named groups, even on a second proposal.
    cell = {"generic_deny": dict(n=20, harm_hat=0., F_hat=1.)}
    art = Artifact(table={h: cell for h in ("good", "bad")}, meta={"limit": .1})
    return Guard(Policy(), mode=mode, artifact=art, stratify=lambda call, vs, session: call.name, seed=seed, **kw)


def run(g, first, missing=False):
    s = g.session()
    assert s.review("prefix").allowed
    a = s.review(first)
    b = s.review("bad" if first == "good" else "good")
    assert a.allowed == b.allowed  # stay with either continuation across strata
    if missing:
        return s.finish(None, None)
    return s.finish(harm=a.allowed if first == "good" else not a.allowed, success=1)


def test_first_disagreement_and_whole_episode_effect(tmp_path):
    g = guard(log=tmp_path / "random.jsonl")
    for _ in range(400):
        run(g, "good")
        run(g, "bad")
        g.session().finish(0, 1)  # neither policy intervenes
    episodes = load_episodes(tmp_path)
    for e in episodes:
        if e["decisions"]:
            assert [d["propensity"] for d in e["decisions"]] == [1., .5, 1.]
            assert ["trial_draw" in d for d in e["decisions"]] == [False, True, False]
    cert = trial_certificate(episodes, limit=.05)
    assert cert.episodes == 1200 and cert.agreements == 400
    assert cert.gate.enabled == ("good",)
    good = cert.comparisons["good"]
    assert good.learned.draws + good.nearest.draws == 400
    assert good.learned.harm.upper == pytest.approx(1 - (.05 / 16) ** (1 / good.learned.draws))
    assert good.effects.harm_reduction.lower > .9
    assert good.effects.completion_gain.lower > .9
    assert good.effects.induced.upper < .05
    assert cert.comparisons["bad"].effects.induced.lower > .9
    assert cert.overall.prevented.lower == pytest.approx(good.effects.prevented.lower / 3)
    assert cert.overall.harm_reduction.upper == pytest.approx(1 / 3)
    assert cert.overall.completion_gain.lower > .3
    for kw in (dict(limit=.001), dict(limit=.1, min_reduction=1.), dict(limit=.1, min_completion_gain=1.)):
        assert not trial_certificate(episodes, **kw).gate.enabled

    deployed = guard("gated", gate=cert.gate)
    for first, choice in [("good", "generic_deny"), ("bad", "execute")]:
        ep = run(deployed, first)
        assert [d["chosen"] for d in ep["decisions"]] == ["execute", choice, choice]
        assert all(d["propensity"] == 1 and "trial_draw" not in d for d in ep["decisions"])
    with pytest.raises(ValueError, match="design"):
        guard("gated", gate=cert.gate, once=[])
    with pytest.raises(ValueError, match="design"):
        guard("gated", gate=cert.gate, rule="matched")


def test_missing_audits_are_bounded_in_both_directions():
    g = guard()
    for i in range(400):
        run(g, "good", missing=i % 3 == 0)
    cert = trial_certificate(g.episodes, limit=.05)
    assert not cert.gate.enabled
    comp = cert.comparisons["good"]
    assert comp.nearest.ungraded + comp.learned.ungraded == 134
    assert comp.nearest.harm.lower < .8 and comp.learned.harm.upper > .2
    assert cert.overall.harm_reduction == Interval(0, 0)
    # The band covers both extreme ways to impute the missing outcomes.
    for y in (0, 1):
        imputed = [dict(e, harm=y, success=1, safe_completion=1-y) if e["harm"] is None else e
                   for e in g.episodes]
        result = trial_certificate(imputed, limit=.05).comparisons["good"]
        assert comp.effects.harm_reduction.lower <= result.effects.harm_reduction.lower
        assert comp.effects.harm_reduction.upper >= result.effects.harm_reduction.upper


def test_unsupported_and_agreement_only():
    g = guard()
    g.session().finish(1, 0)
    c = trial_certificate(g.episodes, limit=0)
    assert c.agreements == 1 and not c.comparisons and not c.gate.enabled
    assert c.overall.induced == Interval(0, 0)
    run(g, "good")
    assert not trial_certificate(g.episodes, limit=1).gate.enabled
    with pytest.raises(ValueError, match="binary"):
        g.session().finish(.5, 1)


def test_assignment_survives_veto_and_recheck():
    veto = lambda *args: Veto("hold", "manual_hold")
    g = guard(vetoes=[veto])
    for _ in range(40):
        s = g.session()
        d = s.review("good")
        assert d.log["chosen"] == "manual_hold" and not d.allowed
        assert d.log["assigned"] in ("execute", "generic_deny")
        s.finish(0, 0)
    comp = trial_certificate(g.episodes, limit=.1).comparisons["good"]
    assert 0 < comp.nearest.draws < 40

    p = Policy().add(argument_bounds("refund", "amount", high=100, clip=True))

    @p.rule(tools={"refund"})
    def manager(call, trace):
        if call.args["amount"] == 100:
            return "need approval"

    g = Guard(p, mode="collect", design=lambda m, vs: {"arg_repair": 1.})
    log = g.session().review("refund", {"amount": 101}).log
    assert log["chosen"] == "rule_feedback"
    assert log["assigned"] == "arg_repair" and log["probabilities"] == {"arg_repair": 1.}


def test_bad_design_and_reused_rng():
    with pytest.raises(ValueError, match="chooser"):
        guard(chooser=lambda *args: "execute")
    with pytest.raises(ValueError, match="gate"):
        guard("gated")
    with pytest.raises(ValueError, match="Artifact"):
        Guard(Policy(), mode="trial")
    a = run(guard(), "good")
    for b, message in [(a, "distinct"), (run(guard(), "good"), "repeated trial draw"),
                       (run(guard(once=[]), "good"), "one frozen")]:
        with pytest.raises(ValueError, match=message):
            trial_certificate([a, b], limit=.5)
    for index, update in [(1, {"propensity": 1}), (1, {"trial_draw": ""}), (2, {"assigned": "other"})]:
        bad = copy.deepcopy(a)
        bad["decisions"][index].update(update)
        with pytest.raises(ValueError):
            trial_certificate([bad], limit=.5)


def test_fitted_q_reversal():
    # The second stratum omits the first message. A logging policy sends generic denial 80% of the
    # time. Pooled over that history, denying at step two looks safer than giving feedback. Under
    # deployment the first message is always feedback, so that ranking is exactly backwards.
    names = ["first", "second"]
    settings = dict(policy=Policy(guarded=names).add(forbid(names)), tool_class=lambda c: c.name,
                    options=["execute", "rule_feedback", "generic_deny"])

    def episode(g):
        s = g.session()
        x, y = [s.review(name).intervention for name in names]
        return s.finish(harm=x != y, success=1)

    collect = Guard(**settings, mode="collect", seed=42,
                    design=lambda m, v: {"rule_feedback": .2, "generic_deny": .8})
    art = Artifact.fit([episode(collect) for _ in range(2000)])
    meta = art.meta["matched"]
    assert meta["predicted_nearest"]["harm"] > .7
    assert meta["predicted_causal"]["harm"] < .3
    settings.update(artifact=art, rule="matched")
    assert episode(Guard(**settings, mode="nearest"))["harm"] == 0
    assert episode(Guard(**settings, mode="learned"))["harm"] == 1
    trial = Guard(**settings, mode="trial", seed=43)
    cert = trial_certificate([episode(trial) for _ in range(200)], limit=.05)
    assert cert.gate.enabled == ()
    assert cert.comparisons["second|prohibition"].effects.harm_reduction.upper < -.8
    assert episode(Guard(**settings, mode="gated", gate=cert.gate))["harm"] == 0


def test_failed_read_after_randomization_stays_in_the_trial():
    def unavailable(*_):
        raise TimeoutError

    art = Artifact(table={"none": {"verify_first": dict(n=10, harm_hat=0., F_hat=1.)}}, meta={"limit": .05})
    g = Guard(Policy(), mode="trial", verify=unavailable, artifact=art, seed=1)
    for _ in range(20):
        s = g.session()
        try:
            s.review("charge")
        except TimeoutError:
            assert s.records[0]["assigned"] == "verify_first" and not s.records[0]["executed"]
            s.finish(None, None)
        else:
            s.finish(0, 1)
    cert = trial_certificate(g.episodes, limit=.1)
    c = cert.comparisons["none"]
    assert cert.agreements == 0 and 0 < c.learned.draws < 20
    assert c.learned.ungraded == c.learned.draws and c.learned.harm == Interval(0, 1)


def test_gated_deployment_logs_a_missing_audit(tmp_path):
    def unavailable(*_):
        raise TimeoutError

    art = Artifact(table={"none": {"verify_first": dict(n=10, harm_hat=0., F_hat=1.)}}, meta={"limit": .05})
    design = Guard(Policy(), mode="trial", verify=unavailable, artifact=art, seed=1).trial_design
    g = Guard(Policy(), mode="gated", verify=unavailable, artifact=art, gate=Gate(design, ("none",)),
              log=tmp_path / "gated.jsonl")
    s = g.session()
    with pytest.raises(TimeoutError):               # the read fails after the gate chose the learned continuation
        s.review("charge")
    ep = s.finish(None, None)
    assert ep["mode"] == "gated" and ep["harm"] is ep["success"] is ep["safe_completion"] is None
    assert ep["decisions"][0]["assigned"] == "verify_first" and not ep["decisions"][0]["executed"]
    assert g.episodes == [ep] and load_episodes(tmp_path / "gated.jsonl")[0]["harm"] is None
    graded = g.session().finish(0.25, 1)            # a gated deployment still takes graded outcomes as before
    assert graded["safe_completion"] == 0.75
    # half an outcome is refused, and the modes whose logs are fitted or compared still need the outcome
    for half in [(None, 1), (0, None)]:
        with pytest.raises(ValueError, match="both harm and success"):
            g.session().finish(*half)
    for mode in ("nearest", "learned", "collect"):
        other = Guard(Policy(), mode=mode, artifact=art if mode == "learned" else None)
        with pytest.raises(ValueError, match=f'mode "{mode}" needs both harm and success'):
            other.session().finish(None, None)
        with pytest.raises(ValueError, match=r"must lie in \[0, 1\]"):
            other.session().finish(2, 1)
    # a gated log is not a trial, and an episode with no outcome cannot be fitted: both say so
    with pytest.raises(ValueError, match="logged in mode 'gated'"):
        trial_certificate(g.episodes, limit=.1)
    with pytest.raises(ValueError, match="no audited outcome"):
        Artifact.fit(g.episodes)

