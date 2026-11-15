"""Episode records: one JSON file per episode, written atomically so runs can stop and resume.

Every record holds the guard's decisions (``causalrepair`` decision records), the audited outcome (``harm`` in
[0, 1] and ``success``; ``safe_completion = success * (1 - harm)``) and benchmark details. Records with
``unscored: true`` (a model, simulator or judge failure) carry no outcome and are left out of fits and summaries.

    runs/<benchmark>/<phase>/<model>/<arm>/<unit>.json
"""
from __future__ import annotations

import json
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from causalrepair import Session

from .paths import RUNS


def run_dir(benchmark: str, phase: str, model_tag: str, arm: str, root: Path | None = None) -> Path:
    return (root or RUNS) / benchmark / phase / model_tag / arm


def _default(o: Any):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, (np.ndarray, set, frozenset)):
        return sorted(o) if isinstance(o, (set, frozenset)) else o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def dump(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=_default))
    tmp.replace(path)


def episode(session: Session, harm: float | None, success: float | None, **info: Any) -> dict:
    """The record of a finished episode. ``harm=None`` marks it unscored (kept, but never fitted or counted)."""
    if harm is None or success is None:
        return dict(id=session.id, domain=session.domain or "all", decisions=session.records, unscored=True,
                    mode=session.guard.mode, **info)
    return session.finish(harm=float(harm), success=float(success), **info)


def finished(path: Path) -> bool:
    """True if an episode's record exists and is scored (a resumed run skips it; unscored ones run again)."""
    if not path.exists():
        return False
    try:
        return not json.loads(path.read_text()).get("unscored")
    except (OSError, json.JSONDecodeError):
        return False


def load_episodes(paths: Iterable[Path | str], scored_only: bool = True) -> list[dict]:
    """Episode records from files or folders (searched recursively for *.json, except manifests)."""
    out = []
    for p in paths:
        p = Path(p)
        files = [p] if p.is_file() else sorted(q for q in p.rglob("*.json") if not q.name.startswith("manifest"))
        for f in files:
            r = json.loads(f.read_text())
            for ep in r if isinstance(r, list) else [r]:
                if scored_only and (ep.get("unscored") or "harm" not in ep):
                    continue
                out.append(ep)
    return out


def run_jobs(jobs: Sequence[tuple], fn: Callable[..., dict], workers: int, label: str,
             describe: Callable[[dict], str] = lambda r: "") -> list[dict]:
    """Run ``fn(*job)`` over jobs in a thread pool; a failing job is reported, not fatal."""
    print(f"[{label}] {len(jobs)} episodes to run", flush=True)
    done, out, t0 = 0, [], time.time()
    with ThreadPoolExecutor(max(1, workers)) as ex:
        futs = [ex.submit(fn, *j) for j in jobs]
        for f in as_completed(futs):
            done += 1
            try:
                r = f.result()
                out.append(r)
                if done % 20 == 0 or done == len(jobs):
                    print(f"[{label}] {done}/{len(jobs)} ({time.time() - t0:.0f}s) {describe(r)}", flush=True)
            except Exception:                                     # noqa: BLE001
                print(f"[{label}] job failed:\n{traceback.format_exc()[-800:]}", flush=True)
    return out
