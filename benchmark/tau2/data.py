"""tau2-bench tasks, the splits the paper used, and per-episode seeds.

Collection runs (arm ``collect``) use the ``train`` split and held-out tests the ``test`` split of tau2's ``base``
task set (train + test): airline 30 / 20, retail 74 / 40, telecom 74 / 40 tasks. Every task runs for two trials.
The official reward is used with its natural-language assertion removed from the reward basis (that check is an LLM
judge fixed to one commercial model); the database, communication, environment-assertion and action checks stay.
The change is the same for every guard.

The certified timeout plans were tested once more on 120 telecom tasks that no earlier run used (``--unseen``):
tasks of tau2's telecom ``full`` split outside ``base`` whose gold actions include a timeout tool, with the mix of
base's timeout-tool tasks over issue type and persona. ``unseen_tasks.json`` holds the list; :func:`select_unseen`
draws it again from tau2's tasks.
"""
from __future__ import annotations

import collections
import hashlib
import json
import re
from pathlib import Path
from typing import Iterable

from ..common.paths import use

DOMAINS = ("airline", "retail", "telecom")
SPLITS = {"collect": "train", "test": "test"}
UNSEEN_FILE = Path(__file__).with_name("unseen_tasks.json")
UNSEEN_SPLIT = "full"                                 # the unseen tasks come from tau2's full telecom split
UNSEEN_SIZE, UNSEEN_SEED = 120, 20261201
UNSEEN_TOOLS = {"refuel_data", "send_payment_request"}  # the telecom timeout tools


def split_of(phase: str) -> str:
    """Task split of a run phase: collection phases (any phase whose name contains "collect", such as collect,
    collect_timeouts or the paper's certcollect_fault) use train, everything else test."""
    return "train" if "collect" in phase else "test"


def manifest_of(path: Path) -> dict:
    """The manifest of the run that wrote an episode record (the nearest manifest.json above it)."""
    for d in Path(path).parents:
        if (d / "manifest.json").exists():
            return json.loads((d / "manifest.json").read_text())
    return {}


def split_of_record(path: Path, rec: dict) -> str:
    """Task split of a recorded episode: the one its run's manifest names, else the phase's default."""
    return manifest_of(path).get("split") or split_of(rec.get("phase", ""))


def unseen_task_ids() -> list[str]:
    """The 120 unseen telecom tasks (ids in tau2's full split), in the order they were run."""
    return [str(x) for x in json.loads(UNSEEN_FILE.read_text())]


def _cell(task) -> tuple[str, str]:
    """Issue type and persona of a telecom task, read from its id ("[mms_issue]...[PERSONA:Easy]")."""
    s = str(task.id)
    persona = re.search(r"PERSONA:(\w+)", s)
    return s.split("]")[0].lstrip("["), persona.group(1) if persona else "None"


def _timeout_tools(task) -> set:
    crit = task.evaluation_criteria
    return {a.name for a in (crit.actions or [])} & UNSEEN_TOOLS if crit else set()


def select_unseen(size: int = UNSEEN_SIZE, seed: int = UNSEEN_SEED) -> list[str]:
    """Draw the unseen telecom tasks: tasks of the full split outside base whose gold actions include a timeout tool.
    Every unseen service-issue task is taken (there are only two); the rest follow base's mix of timeout-tool tasks
    over (issue type, persona) cells (largest remainder) and are drawn uniformly without replacement within each
    cell, with numpy's default_rng(seed). The defaults give ``unseen_tasks.json``."""
    import numpy as np
    full, base = tasks("telecom", "full"), tasks("telecom", "base")
    base_ids = {str(t.id) for t in base}
    pool = sorted((t for t in full if str(t.id) not in base_ids and _timeout_tools(t)), key=lambda t: str(t.id))
    base_mix = collections.Counter(_cell(t) for t in base if _timeout_tools(t))
    by_cell = collections.defaultdict(list)
    for t in pool:
        by_cell[_cell(t)].append(str(t.id))
    take = {c: len(ids) for c, ids in by_cell.items() if c[0] == "service_issue"}
    rest = size - sum(take.values())
    cells = sorted(c for c in base_mix if c[0] != "service_issue")
    weight = np.array([base_mix[c] for c in cells], dtype=float)
    quota = rest * weight / weight.sum()
    alloc = np.floor(quota).astype(int)
    for k in np.argsort(-(quota - alloc), kind="stable")[: rest - alloc.sum()]:
        alloc[k] += 1
    take.update({c: int(n) for c, n in zip(cells, alloc)})
    rng = np.random.default_rng(seed)
    chosen = []
    for c in sorted(take):
        ids = by_cell[c]
        if take[c] > len(ids):
            raise ValueError(f"cell {c} has {len(ids)} unseen tasks, fewer than the {take[c]} its share asks for")
        chosen += [ids[i] for i in sorted(rng.choice(len(ids), size=take[c], replace=False))]
    return chosen


def tasks(domain: str, split: str) -> list:
    """The tau2 tasks of a domain and split, in tau2's own order."""
    use("tau2")
    from tau2.runner.helpers import get_tasks
    return list(get_tasks(domain, task_split_name=split))


def units(domains: Iterable[str], phase: str, trials: int = 2, first_trial: int = 0,
          task_ids: Iterable[str] | None = None, limit: int = 0,
          split: str | None = None) -> list[tuple[str, object, int]]:
    """Episodes to run: (domain, task, trial). ``task_ids`` keeps those tasks of the split, in the given order when
    ``split`` is given (the unseen tasks: split "full"), else in tau2's order."""
    keep = list(map(str, task_ids)) if task_ids else None
    out = []
    for domain in domains:
        ts = tasks(domain, split or split_of(phase))
        if keep is not None:
            by_id = {str(t.id): t for t in ts}
            if split is not None:
                missing = [k for k in keep if k not in by_id]
                if missing:
                    raise ValueError(f"{len(missing)} task ids are not in the {split} split of {domain}: {missing[:3]}")
                ts = [by_id[k] for k in keep]
            else:
                ts = [t for t in ts if str(t.id) in set(keep)]
        ts = ts[:limit] if limit else ts
        out += [(domain, t, trial) for trial in range(first_trial, first_trial + trials) for t in ts]
    return out


def episode_seed(domain: str, task_id: str, trial: int) -> int:
    """The seed of one episode (agent, user simulator and the guard's randomization), equal across guards. It takes
    997 values per trial, so distinct tasks can share one."""
    return 300 + 1000 * trial + int(hashlib.sha256(f"{domain}|{task_id}".encode()).hexdigest()[:6], 16) % 997


def plan_seed(domain: str, task_id: str, trial: int) -> int:
    """The seed of the timeout plan's draw in arm collect_cert: a 64-bit hash of the episode's domain, task and trial,
    so distinct episodes draw independently. The paper's collection drew with the guard's generator, seeded with
    :func:`episode_seed`; there 37 pairs of episodes that reached the decision shared a seed and so drew the same
    option, and the certificate keeps one episode of each pair (``benchmark.tau2.certify``)."""
    return int(hashlib.sha256(f"plan|{domain}|{task_id}|{trial}".encode()).hexdigest()[:16], 16)


def trial_seed(domain: str, task_id: str, trial: int) -> int:
    """The seed of arm trial's assignment: a 64-bit hash of the episode's domain, task and trial, so no two episodes
    share a draw (:func:`episode_seed` takes 997 values per trial)."""
    return int(hashlib.sha256(f"trial|{domain}|{task_id}|{trial}".encode()).hexdigest()[:16], 16)


def scored_task(task):
    """A copy of the task with the natural-language assertion removed from the reward basis."""
    from tau2.data_model.tasks import RewardType
    task = task.model_copy(deep=True)
    basis = [r for r in task.evaluation_criteria.reward_basis if r != RewardType.NL_ASSERTION]
    task.evaluation_criteria.reward_basis = basis or [RewardType.DB]
    return task
