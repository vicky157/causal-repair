"""CAR-bench tasks, the paper's split and seeds, and the local copies of the benchmark and its dataset.

CAR-bench (Kirmayr et al., 2026; github.com/CAR-bench/car-bench) is an in-car voice assistant benchmark: a written
policy the agent receives (19 tagged rules), a simulated user, and a grader that combines the final car state, the
tools used, tool errors and policy checks (code checks plus a model judge). Its tasks and mock data are a Hugging
Face dataset. Both are used at the revisions the paper used (``python -m benchmark.fetch carbench``) and offline:
tasks and mock data come from the local dataset copy, never from the hub.

Split (fixed before any episode ran): base and disambiguation tasks; the dataset's train split for collection (50
base + 31 disambiguation tasks), its test split for the test (50 + 25); 3 trials each. Hallucination tasks are not
run: the benchmark does not score policies on them, and the guard checks only the written policy.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Iterable

from ..common.paths import BENCH

# git url, pinned revision, directory under BENCH, import path inside it
SOURCE = ("https://github.com/CAR-bench/car-bench.git", "ce6dc9d08f4ff81eb4c1a5c317aff25112ee950b", "car-bench", ".")
# Hugging Face dataset id, pinned revision, directory under BENCH
DATASET = ("johanneskirmayr/car-bench-dataset", "1fcf24ad802c42e04a0d8fe05b5ca0d481a4e7af", "car-bench-dataset")
TYPES = ("base", "disambiguation")
TRIALS = 3
OFFLINE = {"LITELLM_LOCAL_MODEL_COST_MAP": "True", "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"}


def code_dir() -> Path:
    """The CAR-bench checkout (raises with the fetch command if it is missing)."""
    d = BENCH / SOURCE[2]
    if not (d / "car_bench").exists():
        raise FileNotFoundError(f"CAR-bench not found at {d}. Run: python -m benchmark.fetch carbench  "
                                f"(or set CAUSALREPAIR_BENCH to the folder that holds {SOURCE[2]}/)")
    return d


def dataset_dir() -> Path:
    """The local copy of the CAR-bench dataset (tasks/ and mock_data/)."""
    d = BENCH / DATASET[2]
    if not (d / "tasks").exists():
        raise FileNotFoundError(f"CAR-bench dataset not found at {d}. Run: python -m benchmark.fetch carbench")
    return d


def has_mock_data() -> bool:
    """True if the dataset copy holds the mock data (routes, places, weather, contacts) that live runs need."""
    try:
        return (dataset_dir() / "mock_data").is_dir()
    except FileNotFoundError:
        return False


def git_revision(d: Path) -> str | None:
    """The revision of the git checkout at ``d``, or None if ``d`` is not the top of a checkout of its own (a plain
    copy inside another repository would otherwise report that repository's revision)."""
    try:
        out = subprocess.run(["git", "-C", str(d), "rev-parse", "--show-toplevel", "HEAD"], capture_output=True,
                             text=True)
    except OSError:
        return None
    lines = out.stdout.splitlines()
    if out.returncode != 0 or len(lines) != 2 or Path(lines[0]).resolve() != Path(d).resolve():
        return None
    return lines[1].strip()


def use() -> Path:
    """Put CAR-bench first on ``sys.path``, offline: LiteLLM's local cost map and no Hugging Face calls. Call it
    before importing ``car_bench``."""
    for k, v in OFFLINE.items():
        os.environ.setdefault(k, v)
    d = str(code_dir().resolve())
    if d in sys.path:
        sys.path.remove(d)
    sys.path.insert(0, d)
    return Path(d)


def read_tasks(task_type: str, split: str) -> list[dict]:
    """The raw task records of one type and split, in the dataset's order (a task's index is its position)."""
    with open(dataset_dir() / "tasks" / f"{task_type}_{split}.jsonl") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_tasks(task_type: str, task_split: str, repo_id: str | None = None) -> list:
    """CAR-bench's own task loader, reading the local dataset copy instead of the Hugging Face hub (the fields
    stored as JSON strings are parsed as CAR-bench parses them)."""
    from car_bench.types import Action, Task
    tasks = []
    for d in read_tasks(task_type, task_split):
        d["context_init_config"] = json.loads(d["context_init_config"])
        d["actions"] = [Action(**x) for x in json.loads(d["actions"])]
        if d.get("removed_part") is not None:
            d["removed_part"] = json.loads(d["removed_part"])
        tasks.append(Task(**d))
    return tasks


def offline() -> None:
    """Make CAR-bench read tasks and mock data from the local dataset copy (call after :func:`use`)."""
    import car_bench.envs.car_voice_assistant.env as E
    import car_bench.envs.car_voice_assistant.mock_data as MD
    E._load_tasks = load_tasks
    MD._resolve_data_directory = lambda: str(dataset_dir() / "mock_data")


def split_of(phase: str) -> str:
    """Collection phases run the train split, every other phase the test split."""
    return "train" if phase.startswith("collect") else "test"


def seed(task_id: str, trial: int) -> int:
    """The episode's seed (the paper's: the same for every agent and arm, so collection draws are reproducible)."""
    return 300 + 1000 * trial + int(hashlib.sha256(f"carbench|{task_id}".encode()).hexdigest()[:6], 16) % 997


def units(phase: str, types: Iterable[str] = TYPES, trials: int = TRIALS, first_trial: int = 0,
          task_ids: Iterable[str] | None = None, limit: int = 0) -> list[tuple[str, str, int, str, int]]:
    """Episodes of a phase: (task type, split, task index, task id, trial)."""
    split, keep = split_of(phase), set(task_ids or ())
    out = []
    for task_type in types:
        sel = [(i, t["task_id"]) for i, t in enumerate(read_tasks(task_type, split))]
        if keep:
            sel = [(i, t) for i, t in sel if t in keep]
        if limit:
            sel = sel[:limit]
        for trial in range(first_trial, first_trial + trials):
            out += [(task_type, split, i, tid, trial) for i, tid in sel]
    return out
