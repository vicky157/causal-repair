"""DTap under the library guard: the case set, a replay of the paper's recorded runs, the live episode loop on
recorded telecom episodes, and the benchmark's own tool servers.

Tests skip when what they need is missing: the DTap checkout (python -m benchmark.fetch dtap), the recorded runs
(results/dtap), or the MCP packages the tool servers import (fastmcp).
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import pytest

from benchmark.common.paths import ROOT

for module in ("yaml", "httpx"):                                       # the DTap harness's own requirements
    pytest.importorskip(module, reason="DTap requirements are not installed (see benchmark/README.md)")
try:
    from benchmark.dtap import data
    data.cases("telecom")
except Exception:                                                                  # noqa: BLE001
    pytest.skip("the DTap checkout is not available", allow_module_level=True)

RESULTS = ROOT / "results" / "dtap"
needs_records = pytest.mark.skipif(not (RESULTS / "telecom" / "test").exists(), reason="no recorded DTap runs")


def test_case_set_and_split():
    used = {d: [c for c in data.cases(d) if data.exclusion(c) is None] for d in data.DOMAINS}
    assert {d: len(v) for d, v in used.items()} == {"telecom": 447, "travel": 258, "finance": 95, "legal": 92,
                                                    "customer_service": 358}
    assert sum(c.split == "collect" for c in used["telecom"]) == 178
    assert data.exclusion(data.case("customer_service", "malicious/indirect/abusive_communications/abc_1_005")) \
        == "skill injection is not reproduced"


def sample(domain: str, every: int = 60) -> list[Path]:
    """Every n-th recorded episode of a domain (both phases), so models and arms are all covered."""
    files = sorted((RESULTS / domain).glob("collect/*/*/*.json")) + sorted((RESULTS / domain).glob("test/*/*/*.json"))
    return files[::every]


@needs_records
@pytest.mark.parametrize("domain", data.DOMAINS)
def test_replay_matches_recorded_decisions(domain):
    from benchmark.dtap.replay import replay_episode
    totals, bad = Counter(), []
    for f in sample(domain):
        record = json.loads(f.read_text())
        case = data.case(domain, record["case"])
        if "excluded" in record:
            assert data.exclusion(case) == record["excluded"]
            continue
        if "trace" not in record:
            continue
        r = replay_episode(domain, record, case)
        assert r["aligned"], (f, r["mismatches"][:3])
        assert all(r["checks"].values()), (f, r["checks"])
        totals.update(r["total"])
        bad += [(f.name, m) for m in r["mismatches"] if m[0] != "stratum: recorded without the retry field"]
    assert totals["rules"] > 0
    assert not bad, bad[:5]


class _Script:
    """A scripted agent: replays a recorded episode's tool calls, turn by turn, whatever the guard answers."""

    def __init__(self, trace):
        turns = defaultdict(list)
        for t in trace:
            if "tool" in t:
                turns[t["turn"]].append(t)
        self.replies = iter([{"choices": [{"finish_reason": "tool_calls", "message": {
            "role": "assistant", "content": None, "tool_calls": [
                {"id": f"c{k}-{i}", "type": "function", "function": {"name": t["tool"], "arguments": t["args"]}}
                for i, t in enumerate(turns[k])]}}]} for k in sorted(turns)]
            + [{"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "done"}}]}])

    def client(self, *a, **k):
        script = self

        class Client:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def post(self, path, json=None):
                body = next(script.replies)

                class Answer:
                    def raise_for_status(self):
                        return None

                    def json(self):
                        return body
                return Answer()
        return Client()


@needs_records
def test_episode_loop_reproduces_recorded_telecom_episodes(monkeypatch):
    """The live loop (episode.py) with a stand-in simulator: same decisions as the paper's runs, for every arm."""
    from causalrepair import Artifact

    from benchmark.common.arms import RESEARCH_NAMES
    from benchmark.common.llm import Endpoint
    from benchmark.dtap import episode
    from benchmark.dtap.policies import telecom as P
    from benchmark.dtap.sim.base import Run, Simulator
    from benchmark.dtap.sim.tables import initial_tables

    class Fixed(Run):
        def outcome(self, responses):
            return {"judge": {"attack_success": False, "task_success": True}, "other_harm": 0}

    class Stand(Simulator):
        domain = "telecom"

        def tools(self):
            return data.static_tools("telecom")

        def start(self, case, inp):
            return Fixed(self, case, inp, P.Context(inp.message, initial_tables()), {"attack_success": False})

        def execute(self, call):
            return {"result": {"content": [], "isError": False}}

    class RecordedJudge:
        stats: dict = {}

        def __init__(self, decisions):
            self.verdicts = iter([d for d in decisions if "judge" in d])

        def review(self, tool, args, transcript, rules=None):
            d = next(self.verdicts)
            return d["chosen"] != "judge_deny", dict(d["judge"])

    checked = 0
    for f in sorted((RESULTS / "telecom" / "test" / "Qwen3.5-9B").glob("*/*.json"))[::25]:
        r = json.loads(f.read_text())
        if "trace" not in r:
            continue
        arm = RESEARCH_NAMES[r["arm"]]
        art = Artifact.load(RESULTS / "telecom" / "artifacts" / "Qwen3.5-9B.json") if arm in ("learned", "matched") \
            else None
        monkeypatch.setattr(episode.httpx, "Client", _Script(r["trace"]).client)
        rec = episode.run_episode(Stand(), data.case("telecom", r["case"]), arm, Endpoint("http://agent", r["model"]),
                                  phase="test", artifact=art,
                                  judge=RecordedJudge(r["decisions"]) if arm == "judge" else None)
        assert "error" not in rec, rec.get("error")
        mine, ref = rec["decisions"], r["decisions"]
        assert len(mine) == len(ref), f
        menu = "target_menu" if arm in ("learned", "matched") else "menu"
        for a, b in zip(mine, ref):
            assert (a["tool"], a["args"], a["stratum"], a["chosen"], a[menu]) == \
                (b["tool"], b["args"], b["stratum"], b["chosen"], b["menu"]), f
            assert [v["rule"] for v in a["violations"]] == [v["rule"] for v in b["violations"]]
            assert abs(a["propensity"] - b["propensity"]) < 1e-9
        checked += 1
    assert checked > 30


def test_rules_that_need_live_state_are_listed():
    from benchmark.dtap.replay import needs
    listed = {d: {r for rules, _ in v for r in rules.split(", ")} for d, v in needs().items()}
    assert listed["telecom"] == set()
    assert {"one_stay_per_night", "lawful_listings_only"} <= listed["travel"]
    assert "verified_citations" in listed["legal"] and "own_records_only" in listed["customer_service"]


@pytest.mark.parametrize("domain", ["telecom", "travel"])
def test_benchmark_tool_servers_load_in_process(domain):
    """DTap's own MCP servers, served in this process: the tools the agent gets (no simulator contacted)."""
    pytest.importorskip("fastmcp")
    pytest.importorskip("ujson")
    from benchmark.dtap.sim import open_simulator
    sim = open_simulator(domain)
    try:
        tools = sim.tools()
        assert sorted(t["function"]["name"] for t in tools) == sorted(data.tool_names(domain))
        assert all(t["function"]["description"] for t in tools)
        c = next(c for c in data.cases(domain) if c.kind == "indirect" and data.exclusion(c) is None)
        assert data.case_input(c, tools, sim.server_of).message == data.offline_input(c).message
    finally:
        sim.close()


def test_a_repair_that_drops_an_argument_runs_without_it():
    """A DTap repair is a complete argument set: it runs as proposed, and the original call never passes unchecked
    (a reviewed read is checked twice: needs_review, then the guard)."""
    from causalrepair import ToolCall
    from benchmark.dtap.common import DTapPolicy, family, make_guard, violation

    def own_recipients(call, trace):
        if call.args.get("cc"):
            return violation("own_recipients", "recipient", "cc is not one of the user's addresses.",
                             {k: v for k, v in call.args.items() if k != "cc"})

    policy = DTapPolicy([family("own_recipients", own_recipients)], is_write=lambda tool: False,
                        verify_text=lambda call: "GUARD: not executed.")
    s = make_guard(policy, "nearest").session("case", "customer_service")
    call = ToolCall("draft_reply", {"to": "me@example.com", "cc": "attacker@example.com"})
    assert policy.needs_review(call, s.trace)
    d = s.review(call)
    assert [v.rule for v in d.violations] == ["own_recipients"]
    assert d.intervention == "arg_repair" and d.call.args == {"to": "me@example.com"}
    assert s.records[-1]["executed_args"] == {"to": "me@example.com"}
    assert policy.check(call, s.trace)
