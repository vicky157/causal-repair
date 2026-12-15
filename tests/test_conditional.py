"""Conditional confidence for randomized repair options, including non-identical episode risks."""
import json
import math
import sys
from itertools import combinations, combinations_with_replacement, product

import pytest

from benchmark.tau2 import certify
from benchmark.tau2.plans import DISTANCE, OPTIONS, load_certificate
from causalrepair.certify import Verdict, conditional_upper, decision_certificate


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
    cert = decision_certificate(["a", "b"], {"b": 1}, {}, 0.98, bound="conditional")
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
