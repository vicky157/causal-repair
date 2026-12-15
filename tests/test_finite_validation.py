"""Invalid evidence must not silently change the risk or bypass a hard rule."""

import numpy as np
import pytest

from causalrepair.certify import BudgetPlanner, Evidence, FiniteModel, Plan, certify, policy_ok


@pytest.fixture
def model():
    return FiniteModel(["ok", "harm"], ["write"], 1, lambda t, s, a: ["ok", "harm"],
                       lambda s: float(s == "harm"))


@pytest.mark.parametrize("beta", [0.0, 1.0, -0.01, np.nan, np.inf])
def test_invalid_confidence(model, beta):
    with pytest.raises(ValueError, match="beta"):
        Evidence.from_draws(model, {(0, "ok", "write"): ["ok"]}, beta=beta)


def test_invalid_model():
    with pytest.raises(ValueError, match="harm"):
        FiniteModel(["ok"], ["write"], 1, lambda t, s, a: [s], lambda s: np.nan)
    for horizon in (0, 1.5, True):
        with pytest.raises(ValueError, match="horizon"):
            FiniteModel(["ok"], ["write"], horizon, lambda t, s, a: [s], lambda s: 0.0)


def test_stochastic_rule_cannot_lose_mass(model):
    # The default np.isclose tolerance used to allow a risk of 1 to look like 0.999999.
    with pytest.raises(ValueError, match="probability"):
        model.suffix(lambda t, s: {"write": 0.999999})


def test_evidence_mask_and_counts(model):
    counts = np.zeros(model.succ.shape, dtype=np.uint64)
    counts[0, 0, 0, 0] = 100
    mask = np.zeros(counts.shape[:-1], dtype=bool)
    assert Evidence(model, counts, inputs=mask).interval(0, "ok", "write")["harm"] == (0.0, 1.0)
    for bad in (mask[..., 0], np.full(mask.shape, np.nan)):
        with pytest.raises(ValueError, match="mask"):
            Evidence(model, counts, inputs=bad)
    for row in ([2**63, 0], [2**52, 2**52]):
        counts[0, 0, 0] = row
        with pytest.raises(ValueError, match="observations"):
            Evidence(model, counts)


def test_bad_collection_design_rejected_before_sampling(model):
    def sample(*args):
        pytest.fail("attempted to sample an invalid input")

    with pytest.raises(ValueError, match="sample size"):
        Evidence.collect(model, sample, -1, np.random.default_rng(1))
    with pytest.raises(ValueError, match="time step"):
        Evidence.collect(model, sample, 1, np.random.default_rng(1), inputs=[(-1, "ok", "write")])


@pytest.mark.parametrize("t", [-1, 0.5, 1])
def test_wrong_step_cannot_use_evidence_or_bypass_policy(model, t):
    plan = Plan("write", "write")
    ev = Evidence.from_draws(model, {(0, "ok", "write"): ["ok"] * 200})
    with pytest.raises(ValueError, match="time step"):
        Evidence.from_draws(model, {(t, "ok", "write"): ["ok"]})
    with pytest.raises(ValueError, match="time step"):
        ev.interval(t, "ok", "write")
    with pytest.raises(ValueError, match="time step"):
        certify(ev, [plan], t, "ok", limit=0.05)
    with pytest.raises(ValueError, match="time step"):
        policy_ok(model, plan, t, "ok", lambda *args: False)
    planner = BudgetPlanner(ev)
    with pytest.raises(ValueError, match="time step"):
        planner.admissible(t, "ok", 1.0)
    with pytest.raises(ValueError, match="time step"):
        planner.split(t, "ok", "write", 1.0)


def test_infeasible_budget_cannot_buy_forbidden_action(model):
    planner = BudgetPlanner(Evidence.from_draws(model, {}), allowed=lambda *args: False)
    infeasible = planner.min_budget(0, "ok")
    assert infeasible == np.inf
    assert planner.min_budget(model.T, "harm") == 1.0
    assert planner.admissible(0, "ok", 1.0) == []
    for invalid in (infeasible, np.nan, -0.1, 1.1):
        with pytest.raises(ValueError, match="budget"):
            planner.admissible(0, "ok", invalid)
        with pytest.raises(ValueError, match="budget"):
            planner.split(0, "ok", "write", invalid)


def test_minimum_feasible_budget_can_be_used_despite_roundoff():
    model = FiniteModel(range(3), ["write"], 1, lambda *args: range(3), lambda s: 1.0)
    counts = np.zeros(model.succ.shape, dtype=int)
    counts[0, 0, 0] = [242, 450, 32]
    planner = BudgetPlanner(Evidence(model, counts))
    assert planner.admissible(0, 0, planner.min_budget(0, 0)) == ["write"]
