"""Reproduce the aggregate τ² analysis without the optional benchmark or its logs."""
import json
import sys

import pytest

from benchmark.tau2 import sensitivity as s
from causalrepair.certify import conditional_upper


@pytest.fixture(scope="module")
def reports():
    return {agent: s.analyze(row) for agent, row in json.loads(s.COUNTS.read_text()).items()}


def test_repeated_draws_and_threshold(reports):
    # The unique seed counts come from test_tau2_timeouts.py's frozen collection check.
    assert {a: r["reached"] for a, r in reports.items()} == {
        "Qwen3.5-0.8B": 374, "Qwen3.5-2B": 323, "Qwen3.5-4B": 336, "Qwen3.5-9B": 307,
        "Qwen3.8-27B": 241, "gpt-oss-120b": 443,
    }
    q = reports["Qwen3.5-0.8B"]["options"]
    for o, n in [("verify_first", 98), ("check_plan", 91)]:
        assert q[o]["conditional"] == pytest.approx([1 - 0.0125 ** (1 / k) for k in (n, n - 5)])
        assert q[o]["passes"] == {"design_valid": "none", "one_sided": "all", "conditional": "all"}
    for size in ("2B", "4B", "9B"):
        v = reports[f"Qwen3.5-{size}"]["options"]["verify_first"]
        assert v["passes"] == {"design_valid": "none", "one_sided": "none", "conditional": "some"}
    for agent, report in reports.items():
        for o in ("verify_first", "check_plan"):
            robust_lower = report["options"][o]["reduction_lower"][0]
            assert (robust_lower > 0) == (agent != "Qwen3.8-27B")


def test_deduplicated_gpt_counts(reports):
    gpt = reports["gpt-oss-120b"]
    assert gpt["allocations"] == 1
    check = gpt["options"]["check_plan"]
    assert check["design_valid"] == pytest.approx([0.0456] * 2, abs=5e-5)
    assert check["one_sided"] == pytest.approx([4 * (1 - 0.0125 ** (1 / 443))] * 2)
    assert check["conditional"] == pytest.approx([1 - 0.0125 ** (1 / 116)] * 2)
    assert check["reduction_lower"] == pytest.approx([0.2337] * 2, abs=5e-5)
    # Conditioning is not uniformly better when an arm happens to get fewer draws.
    verify = gpt["options"]["verify_first"]
    assert verify["conditional"][0] > verify["one_sided"][0]


def test_effect_uses_one_joint_removal():
    row = dict(draws=dict(zip(s.OPTIONS, [3, 1, 3, 1])), harms=dict(zip(s.OPTIONS, [2, 0, 0, 0])),
               shared_seeds_in_counts=1)
    result = s.analyze(row)
    assert result["allocations"] == 3
    # The single repeat is a harm or non-harm in nearest, or a non-harm in verify.
    def effect(n, x, nv):
        return 1 - conditional_upper(n - x, n, 0.0125) - conditional_upper(0, nv, 0.0125)

    values = [effect(2, 1, 3), effect(2, 2, 3), effect(3, 2, 2)]
    assert result["options"]["verify_first"]["reduction_lower"] == pytest.approx([min(values), max(values)])
    assert min(values) > effect(2, 1, 2)  # impossible to remove one draw from each
    with pytest.raises(ValueError, match="repeated draws"):
        s.analyze(dict(row, shared_seeds_in_counts=5))


def test_across_agents_cli(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["sensitivity", "--across-agents", "--json"])
    s.main()
    output = json.loads(capsys.readouterr().out)
    assert output["beta_per_agent"] == pytest.approx(0.05 / 6)
    reports = output["results"]
    gpt = reports["gpt-oss-120b"]["options"]["check_plan"]
    assert gpt["conditional"][0] == pytest.approx(1 - (0.05 / 24) ** (1 / 116))
    reductions = {a: min(r["options"][o]["reduction_lower"][0] for o in ("verify_first", "check_plan"))
                  for a, r in reports.items()}
    assert reductions.pop("Qwen3.8-27B") < 0
    assert len(reductions) == 5
    assert min(reductions.values()) == pytest.approx(0.1275577)


def test_label_errors_share_budget_across_both_arms():
    row = dict(draws=dict.fromkeys(s.OPTIONS, 30), harms=dict.fromkeys(s.OPTIONS, 5), shared_seeds_in_counts=0)
    result = s.analyze(row, label_errors=3)["options"]["verify_first"]
    lo = lambda x: 1 - conditional_upper(30 - x, 30, .0125)
    hi = lambda x: conditional_upper(x, 30, .0125)
    assert result["reduction_lower"][0] == min(lo(5 - k) - hi(8 - k) for k in range(4))
    assert result["conditional"][0] == hi(8)
    with pytest.raises(ValueError, match="label errors"):
        s.analyze(row, label_errors=-1)
