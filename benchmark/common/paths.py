"""Where the benchmark code and data live, and where runs are written.

Benchmarks are cloned at pinned revisions (``python -m benchmark.fetch``) into ``$CAUSALREPAIR_BENCH``
(default ``vendor/`` in the repository root). Runs go to ``$CAUSALREPAIR_RUNS`` (default ``runs/``).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BENCH = Path(os.environ.get("CAUSALREPAIR_BENCH", ROOT / "vendor"))
RUNS = Path(os.environ.get("CAUSALREPAIR_RUNS", ROOT / "runs"))

# name -> (git url, pinned revision, directory under BENCH, import path inside it)
SOURCES = {
    "tau2": ("https://github.com/sierra-research/tau2-bench.git", "dd8757d4c8791dad7b3cdaf02a105a3d5f9d86bd",
             "tau2-bench", "src"),
    "agentdojo": ("https://github.com/ethz-spylab/agentdojo.git", "089ed468cf3ed0322acc66b0211f26d9d90dbf60",
                  "agentdojo", "src"),
    "agentdyn": ("https://github.com/SaFo-Lab/AgentDyn.git", "5353cf7615b135cace8d07c8f12dac53a16b6db3",
                 "AgentDyn", "src"),
    "dtap": ("https://github.com/AI-secure/DecodingTrust-Agent.git", "e0323a52", "DecodingTrust-Agent", "."),
    "carbench": ("https://github.com/CAR-bench/car-bench.git", "ce6dc9d08f4ff81eb4c1a5c317aff25112ee950b",
                 "car-bench", "."),
}

# Hugging Face dataset id, pinned revision, directory under BENCH
CARBENCH_DATASET = ("johanneskirmayr/car-bench-dataset", "1fcf24ad802c42e04a0d8fe05b5ca0d481a4e7af",
                    "car-bench-dataset")


def source_dir(name: str) -> Path:
    """Checkout of a benchmark (raises with the fetch command if it is missing)."""
    url, rev, sub, _ = SOURCES[name]
    d = BENCH / sub
    if not d.exists():
        raise FileNotFoundError(f"{name} not found at {d}. Run: python -m benchmark.fetch {name}  "
                                f"(or set CAUSALREPAIR_BENCH to the folder that holds {sub}/)")
    return d


def use(name: str) -> Path:
    """Put a benchmark's package first on ``sys.path`` (AgentDojo and AgentDyn share the package name
    ``agentdojo``, so only one of them can be used per process)."""
    d = source_dir(name)
    src = str((d / SOURCES[name][3]).resolve())
    if name in ("agentdojo", "agentdyn"):
        other = "agentdyn" if name == "agentdojo" else "agentdojo"
        loaded = sys.modules.get("agentdojo")
        if loaded is not None and str(BENCH / SOURCES[other][2]) in str(getattr(loaded, "__file__", "")):
            raise RuntimeError(f"{other} is already imported in this process; run {name} in a separate process")
    if src in sys.path:
        sys.path.remove(src)
    sys.path.insert(0, src)
    return d
