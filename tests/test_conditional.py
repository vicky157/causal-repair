"""Conditional confidence for randomized repair options, including non-identical episode risks."""
import json
import math
import sys
from itertools import combinations, combinations_with_replacement, product

import pytest

from benchmark.tau2 import certify
from benchmark.tau2.plans import DISTANCE, OPTIONS, load_certificate
from causalrepair.certify import (Verdict, batch_weights, clopper_pearson, common_interval, conditional_upper,
                                  decision_certificate)


def test_exact_coverage_for_heterogeneous_episodes():
    """Enumerate the assignment and response law directly, with probabilities in quarters.

    Conditional on n assignments to this arm, all size-n subsets are equally likely. The target
    is the mean over the whole reached cohort, including the episodes assigned to other arms.
    """
    levels = (0.0125, 0.05, 0.25, 0.4)
    bounds = {(n, a): [conditional_upper(k, n, a) for k in range(n + 1)]
              for n in range(6) for a in levels}
    for m in range(1, 6):
        for risks in combinations_with_replacement(range(5), m):
            mean = sum(risks) / (4 * m)
            for n in range(m + 1):
                mass = [0] * (n + 1)
                for subset in combinations(risks, n):
                    for bits in product((0, 1), repeat=n):
                        mass[sum(bits)] += math.prod(p if y else 4 - p for p, y in zip(subset, bits))
                total = math.comb(m, n) * 4**n
                assert sum(mass) == total
                for a in levels:
                    misses = sum(w for w, u in zip(mass, bounds[n, a]) if u + 1e-14 < mean)
                    assert misses / total <= a, (risks, n, a)


def test_one_non_event_needs_a_correction():
    # Two assigned episodes with risks 1 and .9497. At k=1 the binomial upper end is sqrt(.95).
    # It misses the mean with probability .0503, just over the .05 error budget.
    p = 0.9497
    assert 1 - p > 0.05
    assert math.sqrt(0.95) < (1 + p) / 2 < conditional_upper(1, 2, 0.05)
    assert conditional_upper(1, 2, 0.05) == pytest.approx(0.975)
    assert conditional_upper(0, 1, 0.05) == pytest.approx(0.95)
    assert conditional_upper(2, 5, 0.05) == pytest.approx(0.8107446225622292)
    assert conditional_upper(1, 3, 0.4) == conditional_upper(1, 3, 0.25)


@pytest.mark.parametrize("k,n,alpha", [
    (-1, 1, 0.05), (2, 1, 0.05), (0, -1, 0.05), (0.1, 2, 0.05), (True, 1, 0.05),
    (0, 0, 0), (0, 1, 1), (0, 5, float("nan")),
])
def test_invalid_evidence(k, n, alpha):
    with pytest.raises(ValueError):
        conditional_upper(k, n, alpha)


def test_conditional_selection_uses_own_draw_counts_and_menu_size():
    draws = dict(zip(OPTIONS, [90, 85, 86, 86]))
    harms = dict(zip(OPTIONS, [35, 0, 0, 0]))

    def choose(limit, **kwargs):
        return decision_certificate(OPTIONS, draws, harms, limit, distance=DISTANCE, bound="conditional", **kwargs)

    cert = choose(0.05)
    assert cert.upper("verify_first") == pytest.approx(1 - (0.05 / 4) ** (1 / 86))
    assert cert.upper("confirm_first") > 0.05
    assert cert.certified_options == ["verify_first", "check_plan"]
    assert cert.certified and cert.selected == "verify_first"
    assert choose(0.05, completion={"check_plan": 0.8}).selected == "check_plan"
    assert choose(0.9, completion={"check_plan": 0.8}).selected == "nearest"
    strict = choose(0.01)
    assert not strict.certified and strict.selected == "nearest" and "no guarantee" in strict.reason
    with pytest.raises(ValueError, match="not on the menu"):
        decision_certificate(OPTIONS, draws, {"typo": 1}, 0.05, bound="conditional")


def test_small_m_and_no_draws():
    # The original method's Hoeffding check does not apply to the conditional method.
    cert = decision_certificate(["a", "b"], {"b": 1}, {"b": 0}, 0.98, bound="conditional")
    assert not cert.hoeffding_ok
    assert cert.certified and cert.selected == "b" and cert.upper("b") == pytest.approx(0.975)
    assert cert.statuses["a"] == Verdict.UNRESOLVED and cert.upper("a") == 1
    empty = decision_certificate(["a", "b"], {}, {}, 1, fallback="b", bound="conditional")
    assert not empty.certified and empty.selected == "b" and "Hoeffding" not in empty.reason


def test_timeout_cli_freezes_conditional_choice(tmp_path, monkeypatch):
    # A small synthetic log where only the conditional bound reaches the requested limit.
    for i, option in enumerate(OPTIONS * 9):
        rec = dict(domain="telecom", task_id=str(i), trial=0, model="test-agent", plan_seed=i,
                   decisions=[dict(option=option, propensity=0.25)],
                   harm=int(option != "check_plan"), reward=1)
        (tmp_path / f"{i}.json").write_text(json.dumps(rec))
    out = tmp_path / "frozen.json"
    monkeypatch.setattr(sys, "argv", ["certify", str(tmp_path), "--bound", "conditional",
                                      "--limit", "0.4", "--out", str(out)])
    certify.main()
    assert load_certificate(out, "test-agent") == {"telecom": "check_plan"}
    t = json.loads(out.read_text())["domains"]["telecom"]
    assert t["bound"] == "conditional" and t["certified"]
    assert t["bound_value"] == pytest.approx(1 - 0.0125 ** (1 / 9))
    assert t["options"]["check_plan"]["conditional"] == t["bound_value"]
    assert t["options"]["check_plan"]["conditional_status"] == "certified"
    assert not t["choices"]["design_valid"]["certified"]
    assert not t["choices"]["fixed_in_advance"]["certified"]


def test_a_left_out_harm_count_is_not_zero():
    """A drawn option without a harm count used to pass as harm-free and could be certified."""
    with pytest.raises(ValueError, match="no count for the drawn options \\['b'\\]"):
        decision_certificate(["a", "b"], {"a": 50, "b": 50}, {"a": 20}, 0.1, bound="fixed_in_advance")
    full = decision_certificate(["a", "b"], {"a": 50, "b": 50}, {"a": 20, "b": 20}, 0.1, bound="fixed_in_advance")
    assert not full.certified                                     # what the complete table says
    with pytest.warns(UserWarning, match="uniformly at random"):
        never = decision_certificate(["a", "b"], {"a": 50}, {"a": 0}, 0.1, bound="fixed_in_advance")
    assert never.certified_options == ["a"]                       # an option that was never drawn needs no count


def test_ungraded_draws_never_show_that_an_option_exceeds_the_limit():
    """Missing grades justify a cautious upper bound, not a claim of harm."""
    menu, draws = ["a", "b"], {"a": 40, "b": 40}
    cert = decision_certificate(menu, draws, {"a": 0, "b": 0}, 0.3, bound="fixed_in_advance", ungraded={"b": 40})
    b = cert.options["b"]
    assert (b.harms, b.ungraded, b.harm) == (0, 40, 1.0)
    assert (b.fixed_lower, b.fixed_upper, b.conditional, b.design_valid) == (0.0, 1.0, 1.0, 1.0)
    assert b.fixed_status is Verdict.UNRESOLVED and b.conditional_status is Verdict.UNRESOLVED
    assert cert.selected == "a" and cert.certified
    as_harm = decision_certificate(menu, draws, {"a": 0, "b": 40}, 0.3, bound="fixed_in_advance")
    assert as_harm.options["b"].fixed_status is Verdict.EXCEEDS    # graded harms can show it; ungraded draws cannot
    part = decision_certificate(menu, draws, {"a": 0, "b": 30}, 0.3, bound="fixed_in_advance", ungraded={"b": 10})
    assert part.options["b"].fixed_status is Verdict.EXCEEDS       # 30 graded harms in 40 draws are enough
    assert part.options["b"].fixed_upper == 1.0 and part.options["b"].fixed_lower == clopper_pearson(30, 40, 0.025)[0]
    with pytest.raises(ValueError, match="harms \\+ ungraded <= draws"):
        decision_certificate(menu, draws, {"a": 0, "b": 31}, 0.3, ungraded={"b": 10})
    with pytest.raises(ValueError, match="not on the menu"):
        decision_certificate(menu, draws, {"a": 0, "b": 0}, 0.3, ungraded={"c": 1})


def test_batches_cover_one_common_population():
    """A collection extended by a top-up: with the option's draws spread unevenly over the batches, the pooled
    interval covers a draw-weighted average, not the average over all decisions. Enumerate the exact law of the
    pooled count (two hypergeometric counts: every decision has a fixed outcome, the option's draws are a uniform
    subset of each batch) and check that the widened interval covers the common average."""
    def pmf(big, bad, n):                                          # harmful decisions among n drawn from a batch
        return {k: math.comb(bad, k) * math.comb(big - bad, n - k) / math.comb(big, n)
                for k in range(max(0, n - (big - bad)), min(bad, n) + 1)}

    worst = 0.0
    for level in (0.05, 0.2):
        for m1, m2 in ((5, 7), (8, 4)):
            for n1, n2 in product(range(1, m1 + 1), range(1, m2 + 1)):
                menu = ["o", "rest"]
                rows = [{"o": n1, "rest": m1 - n1}, {"o": n2, "rest": m2 - n2}]
                low, high, unseen = batch_weights(menu, {o: rows[0][o] + rows[1][o] for o in menu}, rows)["o"]
                assert unseen == 0 and low <= 1 <= high
                for bad1, bad2 in product(range(m1 + 1), range(m2 + 1)):
                    theta = (bad1 + bad2) / (m1 + m2)
                    miss = 0.0
                    for (k1, q1), (k2, q2) in product(pmf(m1, bad1, n1).items(), pmf(m2, bad2, n2).items()):
                        lo, hi = common_interval(*clopper_pearson(k1 + k2, n1 + n2, level), low, high)
                        miss += q1 * q2 * (not lo - 1e-12 <= theta <= hi + 1e-12)
                    worst = max(worst, miss / level)
                    assert miss <= level + 1e-12, (level, m1, m2, n1, n2, bad1, bad2)
    assert worst > 0.25                                            # not vacuous: some case uses much of the level
    # Without the widening the pooled interval can miss with certainty: every decision of the first batch harms,
    # none of the second does, and the option drew 4 of its 40 episodes from the first batch.
    rows = [{"o": 4, "rest": 36}, {"o": 36, "rest": 4}]
    lo, hi = clopper_pearson(4, 40, 0.0125)
    assert hi < 0.5                                                # the common average is 40 / 80
    low, high, _ = batch_weights(["o", "rest"], {"o": 40, "rest": 40}, rows)["o"]
    assert (low, high) == (pytest.approx(0.5 / 0.9), pytest.approx(5.0))
    assert common_interval(lo, hi, low, high)[0] <= 0.5 <= common_interval(lo, hi, low, high)[1]


def test_batches_in_a_decision_certificate():
    menu = ["a", "b"]
    draws, harms = {"a": 120, "b": 120}, {"a": 0, "b": 0}
    even = [{"a": 60, "b": 60}, {"a": 60, "b": 60}]
    skew = [{"a": 90, "b": 60}, {"a": 30, "b": 60}]
    one = decision_certificate(menu, draws, harms, 0.05, bound="fixed_in_advance")
    same = decision_certificate(menu, draws, harms, 0.05, bound="fixed_in_advance", batches=even)
    assert same.batches == 2 and one.batches == 1
    assert same.options["a"].fixed_upper == one.options["a"].fixed_upper       # equal shares: nothing to widen
    wide = decision_certificate(menu, draws, harms, 0.05, bound="fixed_in_advance", batches=skew)
    a, b = wide.options["a"], wide.options["b"]
    # batch shares of all decisions: 150/240 and 90/240; of a's draws: 90/120 and 30/120
    assert a.weights == (pytest.approx((150 / 240) / (90 / 120)), pytest.approx((90 / 240) / (30 / 120)))
    assert a.fixed_upper == pytest.approx(1.5 * one.options["a"].fixed_upper)
    assert a.conditional == pytest.approx(1.5 * one.options["a"].conditional)
    assert b.weights == (pytest.approx(0.75), pytest.approx(1.25))
    assert a.design_valid == 1.0 and a.design_status is Verdict.UNRESOLVED     # no design-valid bound for batches
    with pytest.raises(ValueError, match="design-valid bound does not cover"):
        decision_certificate(menu, draws, harms, 0.05, batches=skew)
    with pytest.raises(ValueError, match="do not add up"):
        decision_certificate(menu, draws, harms, 0.05, bound="conditional", batches=[{"a": 60, "b": 60}])
    with pytest.raises(ValueError, match="not on the menu"):
        batch_weights(menu, draws, [{"a": 120, "b": 120, "c": 1}])
    # a batch that never drew the option: its share of the decisions is not bounded by the data
    gap = [{"a": 120, "b": 60}, {"a": 0, "b": 60}]
    low, high, unseen = batch_weights(menu, draws, gap)["a"]
    assert unseen == pytest.approx(60 / 240) and (low, high) == (pytest.approx(0.75), pytest.approx(0.75))
    assert decision_certificate(menu, draws, harms, 0.05, bound="conditional", batches=gap).options["a"].conditional > 0.25
    assert batch_weights(menu, draws, None) == {"a": (1.0, 1.0, 0.0), "b": (1.0, 1.0, 0.0)}
    assert common_interval(0.2, 0.6) == (0.2, 0.6)
