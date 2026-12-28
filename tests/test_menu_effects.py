"""Menu effects: every option of a one-decision menu against a baseline, from the counts of a randomized collection."""
from itertools import product

import pytest

from causalrepair import menu_effects
from causalrepair.certify import clopper_pearson, conditional_upper, decision_certificate
from causalrepair.trial import Interval


def test_intervals_effects_and_support():
    menu = ["retry", "confirm", "check"]
    r = menu_effects(menu, dict(retry=80, confirm=80, check=80), dict(retry=36, confirm=30, check=0),
                     dict(retry=40, confirm=44, check=70))
    assert r.baseline == "retry" and r.reached == 240 and r.alpha == pytest.approx(0.05 / 12)
    hi = lambda k, n: conditional_upper(k, n, r.alpha)                                # noqa: E731
    assert r.arms["check"].harm == Interval(0., hi(0, 80))
    assert r.arms["retry"].harm == Interval(1 - hi(44, 80), hi(36, 80))
    assert r.arms["check"].safe_completion == Interval(1 - hi(10, 80), hi(70, 80))
    e = r.effects["check"]
    assert e.harm_reduction == Interval(1 - hi(44, 80) - hi(0, 80), hi(36, 80))
    assert e.completion_gain.lower == pytest.approx(1 - hi(10, 80) - hi(40, 80))
    assert e.harm_reduction.lower > 0.2 and e.completion_gain.lower > 0.05
    assert e.prevented.lower == e.harm_reduction.lower and e.induced == Interval(0., hi(0, 80))
    assert r.effects["confirm"].harm_reduction.lower < 0 < r.effects["confirm"].harm_reduction.upper
    assert set(r.effects) == {"confirm", "check"}
    # the gate's three tests: a harm limit, no more harm and no less completion than the baseline
    assert r.supported(0.10) == ["check"] and r.supported(0.05) == []
    assert r.supported(0.10, min_reduction=0.5) == []
    assert r.supported(0.10, min_completion_gain=0.3) == []
    # a tolerated completion loss cannot rescue an option that does not cut harm
    assert r.supported(1.0, min_completion_gain=-1.0) == ["check"]
    # every harm upper limit is also a valid one-decision bound, looser than the dedicated one (more tails)
    assert r.arms["check"].harm.upper > conditional_upper(0, 80, 0.05 / 3)


def test_baseline_ungraded_and_bad_counts():
    menu = ["a", "b"]
    r = menu_effects(menu, dict(a=10, b=10), dict(a=2, b=1), dict(a=5, b=6), baseline="b", ungraded=dict(a=3))
    assert list(r.effects) == ["a"] and r.arms["a"].ungraded == 3
    hi = lambda k, n: conditional_upper(k, n, 0.05 / 8)                               # noqa: E731
    # an ungraded draw may be a harm or a safe completion: the interval holds whichever it was
    assert r.arms["a"].harm == Interval(1 - hi(8, 10), hi(5, 10))
    assert r.arms["a"].safe_completion == Interval(1 - hi(5, 10), hi(8, 10))
    full = menu_effects(menu, dict(a=10, b=10), dict(a=5, b=1), dict(a=5, b=6), baseline="b")
    assert r.arms["a"].harm.upper == full.arms["a"].harm.upper
    never = menu_effects(menu, dict(a=0, b=10), dict(b=1), dict(b=6))
    assert never.arms["a"].harm == Interval(0., 1.) and never.supported(1.0, min_completion_gain=-1) == []
    for bad in (dict(harms=dict(a=6, b=1)),                       # harms + completions exceed the draws
                dict(draws=dict(a=10, b=10, c=4)),                # an option that is not on the menu
                dict(completions=dict(a=0.5, b=6)),               # a rate passed for a count
                dict(baseline="c"), dict(beta=0.), dict(ungraded=dict(a=4))):
        kw = dict(draws=dict(a=10, b=10), harms=dict(a=2, b=1), completions=dict(a=5, b=6), ungraded=dict(a=3))
        kw.update(bad)
        with pytest.raises(ValueError):
            menu_effects(menu, **kw)
    with pytest.raises(ValueError):
        menu_effects(["a", "a"], {}, {}, {})


def _joint(ps):
    """The exact law of (harms, safe completions) over independent episodes with (harm, completion) probabilities."""
    law = {(0, 0): 1.0}
    for p, q in ps:
        new = {}
        for (h, f), w in law.items():
            for dh, df, pr in ((1, 0, p), (0, 1, q), (0, 0, 1 - p - q)):
                if pr > 0:
                    new[h + dh, f + df] = new.get((h + dh, f + df), 0.0) + w * pr
        law = new
    return law


def test_exact_simultaneous_coverage_three_options():
    """Enumerate every assignment and outcome of small heterogeneous cohorts: given the option counts, all twelve
    limits and so every effect hold together at least as often as claimed."""
    beta = 0.2
    cohorts = [
        # per episode and option: (P(harm), P(safe completion)); risks differ across episodes and options
        [((1.0, 0.0), (0.0, 1.0), (0.3, 0.3)), ((0.0, 1.0), (0.0, 0.2), (0.9, 0.1)), ((0.5, 0.5), (0.0, 1.0), (0.0, 0.0)),
         ((0.9, 0.0), (0.1, 0.9), (0.2, 0.8)), ((0.0, 0.0), (0.0, 1.0), (1.0, 0.0))],
        [((0.95, 0.05), (0.0, 1.0), (0.5, 0.0))] * 2 + [((1.0, 0.0), (0.05, 0.95), (0.0, 0.5))] * 4,
    ]
    worst = 0.0
    for cohort in cohorts:
        M, menu = len(cohort), ["a", "b", "c"]
        truth = {o: (sum(e[j][0] for e in cohort) / M, sum(e[j][1] for e in cohort) / M) for j, o in enumerate(menu)}
        miss, weight = {}, {}
        for assign in product(range(3), repeat=M):
            sizes = tuple(assign.count(j) for j in range(3))
            ok = 1.0                                              # the arms are independent given the assignment
            for j, o in enumerate(menu):
                n, law = sizes[j], _joint([cohort[i][j] for i in range(M) if assign[i] == j])
                good = 0.0
                for (h, f), w in law.items():
                    arm = menu_effects(menu, {o: n}, {o: h}, {o: f}, beta=beta).arms[o]
                    if (arm.harm.lower - 1e-12 <= truth[o][0] <= arm.harm.upper + 1e-12 and
                            arm.safe_completion.lower - 1e-12 <= truth[o][1] <= arm.safe_completion.upper + 1e-12):
                        good += w
                ok *= good
            miss[sizes] = miss.get(sizes, 0.0) + 1 - ok
            weight[sizes] = weight.get(sizes, 0) + 1
        for sizes in miss:                                        # coverage holds given every vector of option counts
            worst = max(worst, miss[sizes] / weight[sizes])
            assert miss[sizes] / weight[sizes] <= beta + 1e-12, (sizes, miss[sizes] / weight[sizes])
    assert 0 < worst <= beta


def test_two_sided_clopper_pearson_also_covers_the_cohort_mean():
    """The interval fixed in advance in the paper: two-sided Clopper-Pearson on an option's own draws. Given the
    draw count it covers the option's average over the whole cohort (Mattner and Tasto, Theorem 1.3; 1.12 on arXiv)."""
    cohort = [1.0, 0.9497, 0.0, 0.3, 0.6, 0.05, 1.0]
    M, mean = len(cohort), sum(cohort) / len(cohort)
    from itertools import combinations
    for n in range(1, M + 1):
        for level in (0.5, 0.1, 0.0125):
            miss = total = 0.0
            for subset in combinations(range(M), n):
                law = _joint([(cohort[i], 0.0) for i in subset])
                for (h, _), w in law.items():
                    lo, hi = clopper_pearson(h, n, level)
                    miss += w * (not lo - 1e-12 <= mean <= hi + 1e-12)
                    total += w
            assert miss / total <= level + 1e-12, (n, level, miss / total)


def test_a_left_out_count_is_not_zero():
    """An incomplete table used to read a left-out count as zero, which could support an option that the complete
    table rejects: no recorded harm for the option, or no recorded completion for the baseline."""
    menu = ["retry", "check"]
    draws, harms, done = dict(retry=80, check=80), dict(retry=36, check=30), dict(retry=40, check=44)
    assert menu_effects(menu, draws, harms, done).supported(0.10, min_completion_gain=-1) == []
    with pytest.raises(ValueError, match="harms gives no count for the drawn options \\['check'\\]"):
        menu_effects(menu, draws, dict(retry=36), done)
    with pytest.raises(ValueError, match="completions gives no count for the drawn options \\['retry'\\]"):
        menu_effects(menu, draws, harms, dict(check=44))
    assert menu_effects(menu, dict(retry=80), dict(retry=36), dict(retry=40)).arms["check"].draws == 0


@pytest.mark.parametrize("table, counts, error", [
    ("draws", {"a": True}, "whole number"),
    ("harms", {"a": 0}, "no count for the drawn options"),
    ("ungraded", {"b": 0.5}, "whole number"),
    ("ungraded", {"typo": 0}, "not on the menu"),
])
def test_both_menu_analyses_reject_invalid_counts(table, counts, error):
    args = dict(menu=["a", "b"], draws={"a": 2, "b": 2}, harms={"a": 0, "b": 1})
    args[table] = counts
    with pytest.raises(ValueError, match=error):
        decision_certificate(**args, limit=0.2)
    with pytest.raises(ValueError, match=error):
        menu_effects(**args, completions={"a": 0, "b": 0})


def test_both_menu_analyses_ignore_empty_batches_and_keep_undrawn_options():
    args = dict(menu=["b", "a", "unused"], draws={"a": 2.0, "b": 2}, harms={"a": 0, "b": 1},
                ungraded={"a": 1}, batches=[{}, {"a": 2}, {"a": 0}, {"b": 2}])
    cert = decision_certificate(**args, limit=0.2, bound="conditional")
    effects = menu_effects(**args, completions={"b": 1, "a": 1})
    assert cert.batches == effects.batches == 2
    assert cert.reached == effects.reached == 4
    assert list(cert.options) == list(effects.arms) == args["menu"]
    for name, arm in effects.arms.items():
        option = cert.options[name]
        assert (arm.draws, arm.harms, arm.ungraded) == (option.draws, option.harms, option.ungraded)
    assert effects.arms["unused"].harm == Interval(0., 1.)
    assert cert.upper("unused") == 1.


def test_batches_compare_options_on_one_population():
    menu = ["retry", "check"]
    draws, harms, done = dict(retry=120, check=120), dict(retry=60, check=0), dict(retry=50, check=100)
    one = menu_effects(menu, draws, harms, done)
    even = menu_effects(menu, draws, harms, done, batches=[dict(retry=60, check=60)] * 2)
    assert even.batches == 2 and even.arms == one.arms and even.effects == one.effects
    skew = menu_effects(menu, draws, harms, done, batches=[dict(retry=90, check=60), dict(retry=30, check=60)])
    r, c = skew.arms["retry"], skew.arms["check"]
    # retry: batch shares of the decisions 150/240 and 90/240, of its draws 90/120 and 30/120
    low, high = (150 / 240) / (90 / 120), (90 / 240) / (30 / 120)
    was = one.arms["retry"].harm
    assert r.harm.lower == pytest.approx(max(low * was.lower, 1 - high * (1 - was.lower)))
    assert r.harm.upper == pytest.approx(min(high * was.upper, 1 - low * (1 - was.upper)))
    assert c.harm.upper == pytest.approx(1.25 * one.arms["check"].harm.upper)
    for arm, old in ((r, one.arms["retry"]), (c, one.arms["check"])):          # never narrower than the pooled one
        for new, ref in ((arm.harm, old.harm), (arm.safe_completion, old.safe_completion)):
            assert new.lower <= ref.lower + 1e-12 and new.upper >= ref.upper - 1e-12
    assert skew.effects["check"].harm_reduction.lower < one.effects["check"].harm_reduction.lower
    assert skew.effects["check"].harm_reduction.lower == pytest.approx(r.harm.lower - c.harm.upper)
    with pytest.raises(ValueError, match="do not add up"):
        menu_effects(menu, draws, harms, done, batches=[dict(retry=90, check=60)])
