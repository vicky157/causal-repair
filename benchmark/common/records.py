"""Episode records: one JSON file per episode, written atomically so runs can stop and resume.

Every record holds the guard's decisions (``causalrepair`` decision records), the audited outcome (``harm`` in
[0, 1] and ``success``; ``safe_completion = success * (1 - harm)``) and benchmark details. Records with
``unscored: true`` (a model, simulator or judge failure) carry no outcome and are left out of fits and summaries
(a timeout certificate counts one that reached its decision as harmed: ``benchmark.tau2.certify``).

    runs/<benchmark>/<phase>/<model>/<arm>/<unit>.json
"""
from __future__ import annotations

import json
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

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
    """The record of a finished episode. ``harm=None`` marks it unscored (kept, but never fitted or counted). In a
    trial or a gated deployment it is logged with no outcome, so that a certificate still counts its assignment."""
    if harm is None or success is None:
        if session.guard.mode in ("trial", "gated"):
            return session.finish(None, None, unscored=True, **info)
        return dict(id=session.id, domain=session.domain or "all", decisions=session.records, unscored=True,
                    mode=session.guard.mode, **info)
    return session.finish(harm=float(harm), success=float(success), **info)


def check_resume(folder: Path, settings: dict, keys: Sequence[str], absent: Mapping[str, Any] | None = None) -> None:
    """Refuse to resume the run in ``folder`` under other settings: its scored episodes would be skipped and its
    manifest replaced, so one manifest would describe two runs. ``keys`` are the settings that change what an
    episode does (the agent, the guard, a certificate's choice, the faults). A key the earlier manifest lacks (it was
    written before the setting existed) is compared with ``absent[key]``, what runs of that time did; a key with no
    such value is not compared."""
    man = Path(folder) / "manifest.json"
    try:
        old = json.loads(man.read_text())
    except (OSError, json.JSONDecodeError):
        return
    if not isinstance(old, dict):
        return
    old = {**json.loads(json.dumps(dict(absent or {}), default=_default)), **old}
    new = json.loads(json.dumps({k: settings.get(k) for k in keys}, default=_default))
    differ = {k: (old[k], new[k]) for k in keys if k in old and old[k] != new[k]}
    if differ:
        shown = "; ".join(f"{k}: {a!r} before, {b!r} now" for k, (a, b) in differ.items())
        raise SystemExit(f"{folder} holds a run with other settings ({shown[:500]}). Resuming would skip its "
                         "episodes and replace its manifest: use another --phase, or move that folder away.")


def finished(path: Path, keep: Callable[[dict], bool] | None = None) -> bool:
    """True if an episode's record exists and is scored: a resumed run skips it, and runs an unscored one again.
    ``keep(record)`` marks unscored records that are final too. In a randomized collection, an episode that failed
    after its draw keeps its first attempt: running it again would replace the failure with a later attempt's outcome,
    so an option whose runs fail more often would look safer."""
    if not path.exists():
        return False
    try:
        rec = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(rec, dict):
        return False
    return not rec.get("unscored") or (keep is not None and bool(keep(rec)))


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
