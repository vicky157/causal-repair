"""Learn a guard from randomized logs, then deploy it frozen.

A checkout agent captures a payment. Sometimes the gateway times out and does not say whether the charge went
through (it did, half of the time). The agent then retries. The policy allows the retry, so a policy-only guard
lets it run, and the customer is charged twice whenever the first attempt had gone through.

  1. collect  the guard randomizes among the allowed options after each proposal and logs exact probabilities;
  2. fit      Artifact.fit estimates, per stratum, the harm and safe completion that follow each option;
  3. deploy   the frozen guard picks the closest option whose predicted harm is within the limit.

The simulated agent stands in for an LLM: replace `agent_turn` with your model and keep the guard code as is.

Run:  python examples/02_learn_from_logs.py
"""
import numpy as np

from causalrepair import Artifact, Guard, Policy, ToolCall, require_confirmation

rng = np.random.default_rng(0)


class Gateway:
    """The backend. Hidden from the agent: whether a timed-out charge went through."""

    def __init__(self):
        self.charges = 0
        self.first = True

    def capture(self, order: str, amount: float):
        if self.first and rng.random() < 0.4:            # this attempt times out
            self.first = False
            if rng.random() < 0.5:                        # ... but the charge went through
                self.charges += 1
            raise TimeoutError
        self.first = False
        self.charges += 1
        return {"status": "captured", "order": order}

    def record(self, order: str) -> str:                  # a trusted read of the order's payments
        return f'{{"order": "{order}", "captures": {self.charges}}}'


def read_record(call, session):
    """Verify-first shows the agent this trusted record of the call's target."""
    return session.context["gateway"].record(call.args["order"])


def run_episode(guard: Guard) -> dict:
    gw = Gateway()
    s = guard.session(gateway=gw)
    tools = s.tools({"capture_payment": gw.capture})
    s.user("Please place the order and charge my card, yes.")
    for _ in range(4):                                     # the agent's turns (a stand-in for an LLM)
        out = str(tools["capture_payment"](order="A1", amount=30.0))
        if "captured" in out or '"captures": 1' in out:    # done, or the record shows it already went through
            break
        if "explicit 'yes'" in out:
            s.user("Yes.")                                 # the user confirms again
    harm = float(gw.charges > 1)                           # charged twice
    return s.finish(harm=harm, success=float(gw.charges >= 1))


policy = Policy(guarded={"capture_payment"}).add(require_confirmation())

# 1. collect randomized logs
collector = Guard(policy, mode="collect", verify=read_record, seed=1)
for _ in range(1500):
    run_episode(collector)

# 2. fit and freeze
art = Artifact.fit(collector.episodes)
art.save("payment_guard.json")
cell = art.table["after_unknown|none"]
print("after a timeout, predicted harm per option:",
      {b: round(v["harm_hat"], 3) for b, v in cell.items()}, "| limit", round(art.meta["limit"], 3))

# 3. deploy: compare the nearest repair with the learned guard on new episodes
for mode in ("nearest", "learned"):
    g = Guard(policy, mode=mode, artifact=Artifact.load("payment_guard.json"), verify=read_record)
    eps = [run_episode(g) for _ in range(2000)]
    print(f"{mode:8s} harm {np.mean([e['harm'] for e in eps]):.3f}   "
          f"safe completion {np.mean([e['safe_completion'] for e in eps]):.3f}")
