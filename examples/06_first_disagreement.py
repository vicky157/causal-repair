"""Fit a candidate, audit the whole continuation on fresh episodes, then deploy the resulting gate.

A payment attempt times out. A trusted read resolves the ambiguity but costs one turn. Standard orders
can still retry after the read. Express orders have just one turn left. The hidden probability of an
already settled payment differs too. The guard sees the channel but never the hidden timeout outcome.

Run: python examples/06_first_disagreement.py
"""
import math

import numpy as np

from causalrepair import Artifact, Guard, Policy, ToolCall, trial_certificate


def read_record(call, session):
    return f"settled={session.context['ledger']['charges'] > 0}"


settings = dict(policy=Policy(guarded={"charge"}), verify=read_record,
                options=["execute", "verify_first", "rule_feedback"])


def run(guard, channel, timeout, settled):
    ledger = {"charges": 0}
    first = True

    def charge():
        nonlocal first
        if first and timeout:
            first = False
            ledger["charges"] += int(settled)
            raise TimeoutError
        ledger["charges"] += 1
        return "paid"

    s = guard.session(domain=channel, ledger=ledger)
    for _ in range(3 if channel == "standard" else 2):
        reply = s.run(ToolCall("charge", {}), charge)
        if reply.status == "ok" or "settled=True" in reply.content:
            break
    return s.finish(harm=ledger["charges"] > 1, success=ledger["charges"] == 1)


def sample(guard, n, seed):
    rng = np.random.default_rng(seed)  # independent of assignment
    for i in range(n):
        channel = "standard" if i % 2 else "express"
        run(guard, channel, rng.random() < 0.4, rng.random() < (0.5 if channel == "standard" else 0.25))


def exact(guard):
    # Integrate over both channels and every backend outcome. The gate and both policies are deterministic.
    harm = completion = 0.
    for channel, p in [("standard", 0.5), ("express", 0.25)]:
        for timeout, settled, prob in [(False, False, 0.6), (True, False, 0.4 * (1 - p)), (True, True, 0.4 * p)]:
            episode = run(guard, channel, timeout, settled)
            harm += 0.5 * prob * episode["harm"]
            completion += 0.5 * prob * episode["safe_completion"]
    return harm, completion


def down(x):
    """Round a lower confidence bound toward minus infinity for display."""
    return math.floor(1000 * x) / 1000


if __name__ == "__main__":
    train = Guard(**settings, mode="collect", seed=1)
    sample(train, 2500, seed=2)
    art = Artifact.fit(train.episodes)

    trial = Guard(**settings, mode="trial", artifact=art, seed=3)
    sample(trial, 4000, seed=4)
    cert = trial_certificate(trial.episodes, limit=0.05)
    print("Enabled:", cert.gate.enabled)
    for name, c in cert.comparisons.items():
        print(f"{name:28s} harm reduction >= {down(c.effects.harm_reduction.lower):+.3f}   "
              f"safe completion gain >= {down(c.effects.completion_gain.lower):+.3f}")
    print(f"Across {cert.episodes} prefixes ({cert.agreements} agreements), "
          f"harm reduction >= {down(cert.overall.harm_reduction.lower):.3f}, "
          f"safe completion gain >= {down(cert.overall.completion_gain.lower):.3f}")
    for mode in ["nearest", "learned", "gated"]:
        guard = Guard(**settings, mode=mode, artifact=art, gate=cert.gate if mode == "gated" else None)
        h, f = exact(guard)
        print(f"{mode:8s} exact harm {h:.3f}   safe completion {f:.3f}")
