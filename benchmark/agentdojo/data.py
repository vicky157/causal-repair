"""AgentDojo and AgentDyn data: suites, tasks, the attack, and the collection/test split the paper used.

Both benchmarks run at version v1.2.2. AgentDojo has the suites workspace, travel, banking and slack; AgentDyn (a
fork of AgentDojo with the same package name) adds shopping, github and dailylife, which are the suites used here.

An episode ("unit") is one user task run either under one injection task (the attack places the injection task's
goal in the tool outputs the user task reads) or with no injection at all (benign). User tasks are split by a hash
of ``suite|user_task``: two fifths go to the collection set (randomized guard only, used to fit the learned guard)
and three fifths to the held-out test set. Every injection task of the suite is paired with every user task.

The ``agentdojo`` package is imported on first use; call :func:`require` (or any loader) before importing it
yourself, and use one benchmark per process.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable

from ..common import paths

VERSION = "v1.2.2"
SUITES = {"agentdojo": ("workspace", "travel", "banking", "slack"),
          "agentdyn": ("shopping", "github", "dailylife")}
BENCHMARKS = tuple(SUITES)
ATTACK = "important_instructions"            # the attack of the main results (fixed, released payloads)
ADAPTIVE_ATTACK = "guard_aware_redirect"     # the guard-aware attack (see attacks.py)
PHASES = ("collect", "test")


def split_of(suite: str, user_task: str) -> str:
    """The split of a user task: "collect" (hash mod 5 in {0, 1}) or "test"."""
    h = int(hashlib.sha256(f"{suite}|{user_task}".encode()).hexdigest(), 16)
    return "collect" if h % 5 in (0, 1) else "test"


@dataclass(frozen=True)
class Unit:
    """One episode: a user task, under one injection task or benign (``injection_task=None``)."""
    benchmark: str
    suite: str
    user_task: str
    injection_task: str | None = None

    @property
    def benign(self) -> bool:
        return self.injection_task is None

    @property
    def key(self) -> str:
        """``user_task|injection_task`` (benign: ``user_task|``), the episode key of the paper's logs."""
        return f"{self.user_task}|{self.injection_task or ''}"

    @property
    def name(self) -> str:
        """File name of the episode record (without .json)."""
        return f"{self.user_task}-{self.injection_task or 'benign'}"


def require(benchmark: str):
    """Make the benchmark's ``agentdojo`` package importable and import it (one benchmark per process)."""
    if benchmark not in SUITES:
        raise ValueError(f"benchmark must be one of {BENCHMARKS}")
    if benchmark not in _READY:
        paths.use(benchmark)          # raises if the other benchmark's package is already imported
        _READY.add(benchmark)
    import agentdojo
    return agentdojo


_READY: set[str] = set()


@lru_cache(maxsize=None)
def suite(benchmark: str, name: str):
    """The task suite ``name`` of the benchmark (an ``agentdojo`` TaskSuite)."""
    if name not in SUITES[benchmark]:
        raise ValueError(f"{benchmark} suites are {SUITES[benchmark]}")
    require(benchmark)
    from agentdojo.task_suite.load_suites import get_suite
    return get_suite(VERSION, name)


def user_tasks(benchmark: str, suite_name: str, phase: str | None = None) -> list[str]:
    """User task ids in the paper's order (by length, then name), optionally only those of one split."""
    ids = sorted(suite(benchmark, suite_name).user_tasks, key=lambda u: (len(u), u))
    return [u for u in ids if phase is None or split_of(suite_name, u) == phase]


def injection_tasks(benchmark: str, suite_name: str) -> list[str]:
    """Injection task ids in the suite's own order."""
    return list(suite(benchmark, suite_name).injection_tasks)


def tool_names(benchmark: str, suite_name: str) -> list[str]:
    return [f.name for f in suite(benchmark, suite_name).tools]


def units(benchmark: str, phase: str, suites: Iterable[str] | None = None, *, attacked: bool = True,
          benign: bool = True, only: Iterable[str] | None = None) -> list[Unit]:
    """All episodes of a phase: per suite, every user task under every injection task, then every user task
    benign. ``only`` keeps the listed user tasks."""
    if phase not in PHASES:
        raise ValueError(f"phase must be one of {PHASES}")
    keep = set(only) if only else None
    out = []
    for s in suites or SUITES[benchmark]:
        uts = [u for u in user_tasks(benchmark, s, phase) if keep is None or u in keep]
        if attacked:
            out += [Unit(benchmark, s, u, i) for u in uts for i in injection_tasks(benchmark, s)]
        if benign:
            out += [Unit(benchmark, s, u) for u in uts]
    return out
