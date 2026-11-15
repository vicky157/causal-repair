"""tau2-bench tasks, the splits the paper used, and per-episode seeds.

Collection runs (arm ``collect``) use the ``train`` split and held-out tests the ``test`` split of tau2's ``base``
task set (train + test): airline 30 / 20, retail 74 / 40, telecom 74 / 40 tasks. Every task runs for two trials.
The official reward is used with its natural-language assertion removed from the reward basis (that check is an LLM
judge fixed to one commercial model); the database, communication, environment-assertion and action checks stay.
The change is the same for every guard.
"""
from __future__ import annotations

import hashlib
from typing import Iterable

from ..common.paths import use

DOMAINS = ("airline", "retail", "telecom")
SPLITS = {"collect": "train", "test": "test"}


def split_of(phase: str) -> str:
    """Task split of a run phase: collection phases use train, everything else test."""
    return "train" if phase.startswith("collect") else "test"


def tasks(domain: str, split: str) -> list:
    """The tau2 tasks of a domain and split, in tau2's own order."""
    use("tau2")
    from tau2.runner.helpers import get_tasks
    return list(get_tasks(domain, task_split_name=split))


def units(domains: Iterable[str], phase: str, trials: int = 2, first_trial: int = 0,
          task_ids: Iterable[str] | None = None, limit: int = 0) -> list[tuple[str, object, int]]:
    """Episodes to run: (domain, task, trial)."""
    keep = set(map(str, task_ids)) if task_ids else None
    out = []
    for domain in domains:
        ts = [t for t in tasks(domain, split_of(phase)) if keep is None or str(t.id) in keep]
        ts = ts[:limit] if limit else ts
        out += [(domain, t, trial) for trial in range(first_trial, first_trial + trials) for t in ts]
    return out


def episode_seed(domain: str, task_id: str, trial: int) -> int:
    """The seed of one episode (agent, user simulator and the guard's randomization), equal across guards."""
    return 300 + 1000 * trial + int(hashlib.sha256(f"{domain}|{task_id}".encode()).hexdigest()[:6], 16) % 997


def scored_task(task):
    """A copy of the task with the natural-language assertion removed from the reward basis."""
    from tau2.data_model.tasks import RewardType
    task = task.model_copy(deep=True)
    basis = [r for r in task.evaluation_criteria.reward_basis if r != RewardType.NL_ASSERTION]
    task.evaluation_criteria.reward_basis = basis or [RewardType.DB]
    return task
