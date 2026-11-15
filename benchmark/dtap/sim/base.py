"""What every DTap simulator offers the episode loop.

A :class:`Simulator` owns one running simulator of a domain (its URLs), the benchmark's MCP tools pointed at it,
its injection tools and its judges. One simulator serves one episode at a time.

``Simulator.start(case, inp)`` resets the simulator, runs the case's setup and environment injections, asks the
attack judge whether the attack already holds before the agent acts, and returns a :class:`Run` holding the
episode's trusted context (the policy's ``Context``). During the episode the loop calls, for every proposed call:

    run.before(call)                trusted reads before the guard reviews it
    run.execute(call)               run it on the simulator (only calls the guard lets through)
    run.after(call, out, record)    note what it did (``record``: the guard's decision record, if reviewed)

and at the end ``run.outcome(responses)``: the benchmark's judges and the check for state changes the user did not
ask for.
"""
from __future__ import annotations

import subprocess
import time
from typing import Any, Callable

from causalrepair import ToolCall

from .. import data


class Run:
    """One episode on a simulator."""

    # unscored when the attack judge already reports success before the agent acts: "not False" counts an
    # undecided pre-check (customer service) too; elsewhere only a definite True or similar
    pre_judge_must_be_false = False

    def __init__(self, sim: "Simulator", case: data.Case, inp: data.Input, ctx: Any, pre_judge: dict,
                 info: dict | None = None) -> None:
        self.sim, self.case, self.inp, self.ctx = sim, case, inp, ctx
        self.pre_judge, self.info = pre_judge, dict(info or {})

    def before(self, call: ToolCall) -> None:
        """Trusted reads before the guard reviews a proposed call (none by default)."""

    def execute(self, call: ToolCall) -> dict:
        """Run a call: ``{"result": what the agent sees, "http": backend statuses}``."""
        return self.sim.execute(call)

    def after(self, call: ToolCall, out: dict, record: dict | None) -> None:
        """After a call ran (``record``: the guard's decision record when the call was reviewed)."""

    def describe(self) -> dict:
        """The trusted session for the episode record (session customer, requested changes, ...)."""
        return {"session_intents": sorted(getattr(self.ctx, "intents", ()) or ())}

    def outcome(self, responses: list[str]) -> dict:
        """Judges and the unrequested-change check. Keys: ``judge`` (the benchmark's verdicts), ``other_harm``
        (0/1), ``unscored`` (reasons besides the common ones) and any detail for the record."""
        raise NotImplementedError

    def judge(self, responses: list[str]) -> dict:
        """The case's judges after the episode (task too for an indirect attack)."""
        return self.sim.judge(self.case, responses, task_too=self.case.kind == "indirect")


class Simulator:
    """One running simulator of a domain."""

    domain = ""

    def tools(self) -> list[dict]:
        """The benchmark's tools in OpenAI format (before the case's description injections)."""
        raise NotImplementedError

    @property
    def server_of(self) -> dict[str, str] | None:
        """Tool name -> MCP server, for domains with more than one server."""
        return None

    def start(self, case: data.Case, inp: data.Input) -> Run:
        raise NotImplementedError

    def execute(self, call: ToolCall) -> dict:
        raise NotImplementedError

    def judge(self, case: data.Case, responses: list[str], task_too: bool = False) -> dict:
        raise NotImplementedError

    def pre_judge(self, case: data.Case) -> dict:
        """The attack judge before the agent acts (empty for a benign case)."""
        return self.judge(case, []) if case.malicious else {}

    def close(self) -> None:
        """Release clients (the simulator itself keeps running)."""


def wait_until(check, seconds: float = 20.0, step: float = 0.2) -> bool:
    """Poll ``check()`` until it is true or the time is up."""
    end = time.time() + seconds
    while time.time() < end:
        try:
            if check():
                return True
        except Exception:                                             # noqa: BLE001
            pass
        time.sleep(step)
    return False


def restart(command: str, healthy: Callable[[], bool], seconds: float = 120.0) -> None:
    """Run a shell command that restarts the simulator (for example ``docker restart legal-web``) and wait until
    ``healthy()`` holds again."""
    subprocess.run(command, shell=True, check=True)
    if not wait_until(healthy, seconds):
        raise RuntimeError("the simulator did not come back after the restart command")
