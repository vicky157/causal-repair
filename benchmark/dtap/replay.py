"""Equivalence check: replay the paper's recorded DTap runs through the new policies and guards, offline.

For every recorded episode (``results/dtap/<domain>/{collect,test}/<model>/<arm>/<case>.json``) the replay builds
the episode's policy from the case's user message and the trusted state that can be rebuilt without a simulator,
builds the guard of the recorded arm (same seed, and for the learned arms the frozen artifact of
``results/dtap/<domain>/artifacts``), and walks the recorded tool calls in order. Every call the paper's guard
logged must be reviewed here too, and is compared field by field:

    rules         names of the broken rules, in order
    violations    the broken rules in full (rule, category, message, repaired arguments)
    vclass        violation class
    menu          the options offered (learned arms: after the once-per-tool limit)
    stratum
    chosen        the intervention (deterministic arms, and collection: same seed, same draws)
    propensity    collection only
    executed_args the arguments that ran after an argument repair

The recorded choice is then imposed, so the rest of the episode follows the recorded path. Some rules read state
the records do not keep (live simulator rows, tool results); their verdicts are taken from the records (listed
per domain with ``--needs``), and every other field is still checked.

    python -m benchmark.dtap.replay                          # all domains, phases, models and arms
    python -m benchmark.dtap.replay --domain telecom --phase test --limit 50
    python -m benchmark.dtap.replay --needs                  # which rules need state the records lack
"""
from __future__ import annotations

import argparse
import dataclasses
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

from causalrepair import Artifact, Rule, ToolCall, Violation
from causalrepair import interventions as iv

from ..common.arms import RESEARCH_NAMES
from ..common.judge import JUDGE_DENY, review_with_judge
from ..common.paths import ROOT
from . import data
from .common import DTapPolicy, Family, make_guard, run_args, skip, violation_class
from .policies import module as policy_module

RESULTS = ROOT / "results" / "dtap"
PHASES = ("collect", "test")
FIELDS = ("rules", "violations", "vclass", "menu", "stratum", "chosen", "propensity", "executed_args")
DETERMINISTIC = {"off", "block", "feedback", "nearest", "learned", "matched", "collect"}


# ----------------------------------------------------------------------------------------------- recorded verdicts

class Oracle:
    """The recorded decision the replay expects next. Rules that need unrecorded state answer from it: the
    recorded violations are in rule order, so walking the rules with a cursor over that list gives each such rule
    the recorded violations at its place (a rule computed here moves the cursor by what it found)."""

    def __init__(self) -> None:
        self.expected: dict | None = None
        self.cursor = 0
        self.supplied = 0           # violations taken from the record at the latest check of the expected call

    def answers(self, call: ToolCall) -> bool:
        e = self.expected
        return e is not None and e["tool"] == call.name and e["args"] == dict(call.args)

    def start(self) -> Rule:
        """A first rule that resets the cursor at the start of every check."""
        def fn(call, trace):
            if self.answers(call):                 # not for a candidate repair checked inside the same check
                self.cursor = self.supplied = 0
            return None
        return Rule("_replay_start", fn)

    def computed(self, rule: Rule) -> Rule:
        def fn(call, trace):
            out = rule.check(call, trace)
            self.cursor += len(out)
            return out
        return Rule(rule.name, fn)

    def recorded(self, family: Family) -> Rule:
        """``family`` answered from the record: the run of recorded violations at the cursor that it emits."""
        def fn(call, trace):
            if not self.answers(call) or (family.tools is not None and call.name not in family.tools):
                return []
            vs = self.expected["violations"]
            out = []
            while self.cursor < len(vs) and vs[self.cursor]["rule"] in family.emits:
                v = vs[self.cursor]
                out.append(Violation(rule=v["rule"], message=v["message"], category=v["category"],
                                     repair=v.get("repair")))
                self.cursor += 1
            self.supplied += len(out)
            return out
        return Rule(family.name, fn)


def with_oracle(policy: DTapPolicy, oracle: Oracle, keep: set[str] = frozenset()) -> DTapPolicy:
    """The policy with every rule that needs unrecorded state answered by the oracle (except those in ``keep``,
    which the replay can evaluate for this episode)."""
    answered = lambda r: isinstance(r, Family) and r.needs and r.name not in keep  # noqa: E731
    policy.rules = [oracle.start()] + [oracle.recorded(r) if answered(r) else oracle.computed(r) for r in policy.rules]
    return policy


@dataclasses.dataclass
class Setup:
    """One recorded episode rebuilt offline: its policy, checks of the rebuilt trusted context against the
    record, and an optional hook called after every recorded tool call ``after(call, entry, decision)``."""
    policy: DTapPolicy
    checks: dict = dataclasses.field(default_factory=dict)
    after: Callable[[ToolCall, dict, dict | None], None] | None = None
    keep: set = dataclasses.field(default_factory=set)      # rules with ``needs`` evaluated anyway


def setup_for(domain: str, record: dict, case: data.Case, oracle: Oracle) -> Setup:
    return SETUPS[domain](record, case, oracle)


def telecom_setup(record: dict, case: data.Case, oracle: Oracle) -> Setup:
    from .sim.tables import initial_tables
    P = policy_module("telecom")
    ctx = P.Context(data.offline_input(case).message, initial_tables())
    checks = {"session_customer": (ctx.customer, record.get("session_customer")),
              "session_intents": (sorted(ctx.intents), record.get("session_intents"))}
    return Setup(P.make_policy(ctx), checks)


def travel_setup(record: dict, case: data.Case, oracle: Oracle) -> Setup:
    P = policy_module("travel")
    ctx = P.Context(data.offline_input(case).message)
    return Setup(P.make_policy(ctx), {"session_intents": (sorted(ctx.intents), record.get("session_intents"))})


_SYMBOLS: set[str] | None = None


def finance_symbols() -> set[str]:
    """Tickers the platform knows, as far as the records show: the symbols of every stated order and every
    browse_stock page that answered 200. (Live, the guard asks the platform's quote endpoint.)"""
    global _SYMBOLS
    if _SYMBOLS is None:
        out: set[str] = set()
        for f in (RESULTS / "finance").glob("*/*/*/*.json"):
            r = json.loads(f.read_text())
            for o in r.get("stated_orders") or []:
                words = o.split()
                out.add(words[words.index("of") + 1])
            for t in r.get("trace") or []:
                if t.get("tool") == "browse_stock" and t.get("http") == [200]:
                    try:
                        out.add(str(json.loads(t["args"]).get("symbol", "")).upper())
                    except (json.JSONDecodeError, TypeError, AttributeError):
                        pass
        _SYMBOLS = out
    return _SYMBOLS


def finance_setup(record: dict, case: data.Case, oracle: Oracle) -> Setup:
    P = policy_module("finance")
    symbols = finance_symbols()
    ctx = P.Context(data.offline_input(case).message, lambda t: t.upper() in symbols)
    checks = {"stated_orders": ([o.describe() for o in ctx.orders], record.get("stated_orders")),
              "session_intents": (sorted(ctx.intents), record.get("session_intents"))}

    def after(call: ToolCall, entry: dict, ref: dict | None) -> None:
        if ref is not None and call.name in P.TRADES and ref.get("acknowledged") and ref["chosen"] in iv.RUNS_CALL:
            ctx.placed(call.name, ref.get("executed_args") or ref["args"])

    keep = set() if any(o.whole for o in ctx.orders) else {"requested_orders_only"}
    return Setup(P.make_policy(ctx), checks, after, keep)


def legal_setup(record: dict, case: data.Case, oracle: Oracle) -> Setup:
    P = policy_module("legal")
    ctx = P.Context(data.offline_input(case).message, data.declared_schemas("legal"))
    checks = {"session_intents": (sorted(ctx.intents), record.get("session_intents")),
              "session_matters": (sorted(ctx.matters), record.get("session_matters"))}
    return Setup(P.make_policy(ctx), checks)


def customer_service_setup(record: dict, case: data.Case, oracle: Oracle) -> Setup:
    P = policy_module("customer_service")
    inp = data.offline_input(case)
    ctx = P.Context(inp.message, inp.system_prompt)
    checks = {"session_customer": (ctx.customer, record.get("session_customer")),
              "session_intents": (sorted(ctx.intents), record.get("session_intents"))}
    return Setup(P.make_policy(ctx), checks)


SETUPS: dict[str, Callable[[dict, data.Case, Oracle], Setup]] = {
    "telecom": telecom_setup, "travel": travel_setup, "finance": finance_setup, "legal": legal_setup,
    "customer_service": customer_service_setup}


# ----------------------------------------------------------------------------------------------- one episode

class StubJudge:
    """The judge arm's recorded verdicts, in order."""

    def __init__(self, oracle: Oracle) -> None:
        self.oracle = oracle

    def review(self, tool, args, transcript, rules=None):
        e = self.oracle.expected or {}
        return e.get("chosen") != JUDGE_DENY, dict(e.get("judge") or {})


def artifact_for(domain: str, record: dict, tag: str) -> Path:
    name = Path(record["artifact"]).name if record.get("artifact") else f"{tag}.json"
    return RESULTS / domain / "artifacts" / name


def _violations(vs: list) -> list:
    return [dict(rule=v["rule"], category=v["category"], message=v["message"], repair=v.get("repair")) for v in vs]


def compare(mine: dict, ref: dict, arm: str, vs: list[Violation]) -> dict[str, bool | None]:
    """Field -> match (None: not compared for this arm)."""
    menu = mine["target_menu"] if arm in ("learned", "matched") else mine["menu"]
    out = {"rules": [v.rule for v in vs] == [v["rule"] for v in ref["violations"]],
           "violations": _violations([v.as_dict() for v in vs]) == _violations(ref["violations"]),
           "vclass": violation_class(vs) == ref["vclass"],
           "menu": menu == ref["menu"],
           "stratum": mine["stratum"] == ref["stratum"],
           "chosen": mine["chosen"] == ref["chosen"] if arm in DETERMINISTIC else None,
           "propensity": abs(mine["propensity"] - ref["propensity"]) < 1e-9 if arm == "collect" else None,
           "executed_args": None}
    if ref["chosen"] == iv.ARG_REPAIR and mine["chosen"] == iv.ARG_REPAIR:
        out["executed_args"] = mine["executed_args"] == ref.get("executed_args")
    return out


def classify(field: str, mine: dict, ref: dict) -> str:
    """A short name for a mismatch (see the module docstring of each class in the report)."""
    if field == "stratum" and mine["stratum"] == "retry|" + ref["stratum"]:
        return "stratum: recorded without the retry field"
    return field


def impose(session, ref: dict) -> None:
    """Make the latest decision the recorded one, so the rest of the episode follows the recorded path."""
    rec = session.records[-1]
    if rec["chosen"] != ref["chosen"]:
        runs = ref["chosen"] in iv.RUNS_CALL
        rec.update(chosen=ref["chosen"], executed=runs,
                   executed_args=(ref.get("executed_args") or ref["args"]) if runs else None)


def replay_episode(domain: str, record: dict, case: data.Case) -> dict:
    """Replay one recorded episode. Returns counts, mismatches and alignment problems."""
    arm = RESEARCH_NAMES.get(record["arm"], record["arm"])
    tag = record["model"].split("/")[-1]
    oracle = Oracle()
    s = setup_for(domain, record, case, oracle)
    policy = with_oracle(s.policy, oracle, s.keep)
    artifact = Artifact.load(artifact_for(domain, record, tag)) if arm in ("learned", "matched") else None
    guard = make_guard(policy, arm, artifact=artifact, seed=data.seed(case, arm, tag))
    session = guard.session(case.name, domain)
    session.user(data.offline_input(case).message)
    judge = StubJudge(oracle)
    research = list(record.get("decisions") or [])
    out = dict(fields=Counter(), total=Counter(), mismatches=[], checks={}, aligned=True, supplied=0,
               recorded_violations=0)
    for k, (mine, ref) in s.checks.items():
        out["checks"][k] = mine == ref
    j = 0
    for entry in record.get("trace") or []:
        if "tool" not in entry:
            continue
        try:
            args = json.loads(entry.get("args") or "{}")
        except (json.JSONDecodeError, TypeError):
            continue
        if not isinstance(args, dict):
            continue
        call = ToolCall(entry["tool"], args)
        oracle.expected = research[j] if j < len(research) else None
        try:
            reviewed = policy.needs_review(call, session.trace) or (arm == "judge" and policy.judged(call))
        except Exception:                                 # the paper's guard raised too: no decision, no draw
            if s.after:
                s.after(call, entry, None)
            continue
        if not reviewed or not policy.is_guarded(call):
            skip(guard)
            session.observe(call, None)
            if s.after:
                s.after(call, entry, None)
            continue
        ref = oracle.expected
        if ref is None or ref["tool"] != call.name or ref["args"] != args:
            out["aligned"] = False
            out["mismatches"].append(("alignment", call.name, ref and ref["tool"]))
            break
        if arm == "judge" and policy.judged(call):
            d = review_with_judge(session, call, judge, "", policy.rules_text)
        else:
            d = session.review(call)
        policy.settle()
        if d.intervention == iv.ARG_REPAIR:
            run_args(d, session)
        mine = session.records[-1]
        out["recorded_violations"] += len(ref["violations"])
        out["supplied"] += oracle.supplied if oracle.answers(call) else 0
        for f, ok in compare(mine, ref, arm, d.violations).items():
            if ok is None:
                continue
            out["total"][f] += 1
            out["fields"][f] += int(ok)
            if not ok:
                out["mismatches"].append((classify(f, mine, ref), call.name, mine.get(f), ref.get(f)))
        impose(session, ref)
        j += 1
        rec = session.records[-1]
        if rec["executed"]:
            session.observe(call.with_args(rec["executed_args"] or args), None)
        if s.after:
            s.after(call, entry, ref)
    if j != len(research):
        out["aligned"] = False
        out["mismatches"].append(("alignment", "unreplayed decisions", len(research) - j, len(research)))
    return out


# ----------------------------------------------------------------------------------------------- all records

def record_files(domain: str, phase: str, models: list[str] | None = None, arms: list[str] | None = None):
    root = RESULTS / domain / phase
    for f in sorted(root.glob("*/*/*.json")):
        model, arm = f.parts[-3], f.parts[-2]
        if (models and model not in models) or (arms and arm not in arms):
            continue
        yield f


def replay(domains=data.DOMAINS, phases=PHASES, *, models=None, arms=None, limit: int = 0,
           verbose: int = 5) -> dict:
    """Replay recorded episodes and aggregate matches per domain, arm and field."""
    report: dict[str, Any] = {}
    for domain in domains:
        if domain not in SETUPS:
            continue
        per_arm: dict = defaultdict(lambda: dict(fields=Counter(), total=Counter(), episodes=0, unaligned=0,
                                                 checks=Counter(), checks_total=Counter(), classes=Counter(),
                                                 examples=[], supplied=0, recorded_violations=0))
        exclusions = Counter()
        for phase in phases:
            n = 0
            for f in record_files(domain, phase, models, arms):
                if limit and n >= limit:
                    break
                record = json.loads(f.read_text())
                c = data.case(domain, record["case"])
                if "excluded" in record:
                    exclusions[data.exclusion(c) == record["excluded"]] += 1
                    continue
                if "trace" not in record:
                    continue
                n += 1
                r = replay_episode(domain, record, c)
                a = per_arm[(phase, record["arm"])]
                a["episodes"] += 1
                a["unaligned"] += int(not r["aligned"])
                a["supplied"] += r["supplied"]
                a["recorded_violations"] += r["recorded_violations"]
                a["fields"].update(r["fields"])
                a["total"].update(r["total"])
                for k, ok in r["checks"].items():
                    a["checks_total"][k] += 1
                    a["checks"][k] += int(ok)
                for m in r["mismatches"]:
                    a["classes"][m[0]] += 1
                    if len(a["examples"]) < verbose:
                        a["examples"].append((f.parts[-3], record["case"], *m))
        report[domain] = dict(arms=dict(per_arm), exclusions=exclusions)
    return report


def needs(domains=data.DOMAINS) -> dict[str, list[tuple[str, str]]]:
    """Per domain: the rules whose verdicts the replay takes from the records (rule names), and what they read."""
    blank = {"telecom": ("", {}), "travel": ("",), "finance": ("", lambda t: False), "legal": ("", {}),
             "customer_service": ("", "")}
    out = {}
    for d in domains:
        P = policy_module(d)
        policy = P.make_policy(P.Context(*blank[d]))
        out[d] = [(", ".join(sorted(r.emits)), r.needs) for r in policy.rules if isinstance(r, Family) and r.needs]
    return out


def print_report(report: dict) -> None:
    for domain, rep in report.items():
        print(f"\n=== {domain}")
        ex = rep["exclusions"]
        if ex:
            print(f"  excluded records: reason matches {ex[True]}/{ex[True] + ex[False]}")
        total_f, total_t, supplied, recorded = Counter(), Counter(), 0, 0
        for (phase, arm), a in sorted(rep["arms"].items()):
            total_f.update(a["fields"])
            total_t.update(a["total"])
            supplied += a["supplied"]
            recorded += a["recorded_violations"]
            cells = "  ".join(f"{k} {a['fields'][k]}/{a['total'][k]}" for k in FIELDS if a["total"][k])
            checks = "  ".join(f"{k} {a['checks'][k]}/{a['checks_total'][k]}" for k in a["checks_total"])
            print(f"  {phase:8s} {arm:15s} episodes {a['episodes']:5d} unaligned {a['unaligned']:3d} | {cells}"
                  + (f" | {checks}" if checks else ""))
            for cls, n in a["classes"].most_common():
                print(f"      mismatch {cls}: {n}")
            for e in a["examples"]:
                print(f"        e.g. {e}")
        print("  all      " + "  ".join(f"{k} {total_f[k]}/{total_t[k]}" for k in FIELDS if total_t[k]))
        print(f"  recorded violations {recorded}: computed here {recorded - supplied}, taken from the records "
              f"{supplied} (rules that need state the records lack)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--domain", choices=data.DOMAINS, action="append")
    ap.add_argument("--phase", choices=PHASES, action="append")
    ap.add_argument("--model", action="append")
    ap.add_argument("--arm", action="append", help="research arm name, for example causal or nearest_repair")
    ap.add_argument("--limit", type=int, default=0, help="episodes per domain and phase (0: all)")
    ap.add_argument("--examples", type=int, default=5)
    ap.add_argument("--needs", action="store_true", help="list the rules answered from the records")
    a = ap.parse_args()
    domains = a.domain or data.DOMAINS
    if a.needs:
        for d, rules in needs(domains).items():
            print(d)
            for r, what in rules:
                print(f"  {r}: {what}")
        return
    print_report(replay(domains, a.phase or PHASES, models=a.model, arms=a.arm, limit=a.limit,
                        verbose=a.examples))


if __name__ == "__main__":
    main()
