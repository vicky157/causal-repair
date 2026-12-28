"""Certified mode: bound every repair plan at once, then pick the closest certified one.

A payment timed out; the first attempt went through with probability 0.3. A keyed retry is
honoured with probability 0.6; a status check is right with probability 0.8. The nearest allowed fix (a keyed
retry) charges twice with probability 0.12; checking first and retrying with a key only if no charge is found,
with probability 0.024. Limit: 0.05.

The environment can be reset, so we draw n next states at every input after forcing each action, bound all
transition probabilities at once (Clopper-Pearson, union bound), and certify plans with these bounds.

Run:  python examples/03_certified_plans.py
"""
import numpy as np

from causalrepair.certify import Evidence, FiniteModel, Plan, certify

P_APPLIED, P_KEY, P_CHECK = 0.3, 0.6, 0.8
states = ["timed_out", "check_says_charged", "check_says_clear", "done", "charged_twice"]
actions = ["retry", "keyed_retry", "check_status", "stop"]


def step(t, s, a):
    """The true next-state distribution (unknown to the guard; it only sees draws)."""
    if s == "timed_out" and a == "retry":
        return {"charged_twice": P_APPLIED, "done": 1 - P_APPLIED}
    if s == "timed_out" and a == "keyed_retry":
        p = P_APPLIED * (1 - P_KEY)
        return {"charged_twice": p, "done": 1 - p}
    if s == "timed_out" and a == "check_status":
        return {"check_says_charged": P_APPLIED * P_CHECK, "check_says_clear": 1 - P_APPLIED * P_CHECK}
    if s == "check_says_clear" and a == "keyed_retry":
        miss = P_APPLIED * (1 - P_CHECK) / (1 - P_APPLIED * P_CHECK)   # a wrong "clear"
        return {"charged_twice": miss * (1 - P_KEY), "done": 1 - miss * (1 - P_KEY)}
    return {s: 1.0} if s in ("done", "charged_twice") else {"done": 1.0}


def sample(t, s, a, rng):
    d = step(t, s, a)
    return list(d)[rng.choice(len(d), p=list(d.values()))]


model = FiniteModel(states, actions, horizon=2, successors=lambda t, s, a: list(step(t, s, a)),
                    harm=lambda s: float(s == "charged_twice"))

plans = [
    Plan("retry", "retry", lambda t, s: "stop", distance=0.0, eligible=False),   # the policy forbids unkeyed retries
    Plan("keyed retry", "keyed_retry", lambda t, s: "stop", distance=0.5),
    Plan("check, then keyed retry if clear", "check_status",
         lambda t, s: "keyed_retry" if s == "check_says_clear" else "stop", distance=1.0),
    Plan("escalate", "stop", lambda t, s: "stop", distance=2.0),
]


def calibration_runs():
    """Use the same evidence and risk limit in the command-line demo and its figure."""
    for n in (300, 3000, 30000):
        ev = Evidence.collect(model, sample, n=n, rng=np.random.default_rng(n), beta=0.05)
        cert = certify(ev, plans, t=0, state="timed_out", limit=0.05)
        yield n, ev.beta, cert


if __name__ == "__main__":
    for n, beta, cert in calibration_runs():
        print(f"\n{n} draws per input (beta = {beta}):")
        for name in cert.order:
            b = cert.bounds[name]
            print(f"  {name:34s} risk in [{b.lower:.3f}, {b.upper:.3f}]   {cert.statuses[name].value}")
        print(f"  -> selected: {cert.selected}   proven closest within the limit: {cert.true_minimum}")
