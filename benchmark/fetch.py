"""Clone the benchmarks at the revisions the paper used.

    python -m benchmark.fetch                 # all
    python -m benchmark.fetch tau2 agentdojo  # some
    python -m benchmark.fetch carbench        # CAR-bench and its dataset

Then install each benchmark's own requirements into your environment, for example
``pip install -e vendor/tau2-bench -e vendor/agentdojo`` (see benchmark/README.md). CAR-bench also needs its dataset
(tasks and mock data), downloaded from Hugging Face at the revision the paper used; this needs ``huggingface_hub``
(one of CAR-bench's requirements).
"""
from __future__ import annotations

import argparse
import subprocess

from .carbench import data as carbench
from .common.paths import BENCH, SOURCES

BENCHMARKS = {**SOURCES, "carbench": carbench.SOURCE}


def fetch(name: str) -> None:
    url, rev, sub, _ = BENCHMARKS[name]
    d = BENCH / sub
    if not d.exists():
        BENCH.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--quiet", url, str(d)], check=True)
    subprocess.run(["git", "-C", str(d), "fetch", "--quiet", "origin"], check=False)
    subprocess.run(["git", "-C", str(d), "checkout", "--quiet", rev], check=True)
    print(f"{name}: {d} at {rev}")
    if name == "carbench":
        fetch_carbench_dataset()


def fetch_carbench_dataset() -> None:
    """CAR-bench's tasks and mock data (48 cities, about 130K places and 1.7M routes, weather, calendars, contacts)
    from its Hugging Face dataset, at the revision the paper used."""
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        raise SystemExit("CAR-bench's dataset is downloaded with huggingface_hub: pip install huggingface_hub "
                         "(or CAR-bench's requirements), then run python -m benchmark.fetch carbench again") from None
    repo, rev, sub = carbench.DATASET
    d = BENCH / sub
    snapshot_download(repo_id=repo, repo_type="dataset", revision=rev, local_dir=str(d),
                      allow_patterns=["README.md", "tasks/*", "mock_data/**"])
    print(f"carbench dataset: {d} at {rev}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help=f"benchmarks to fetch: {', '.join(BENCHMARKS)} (default: all)")
    names = ap.parse_args().names or list(BENCHMARKS)
    unknown = [n for n in names if n not in BENCHMARKS]
    if unknown:
        ap.error(f"unknown benchmark(s) {unknown}; choose from {list(BENCHMARKS)}")
    for name in names:
        fetch(name)


if __name__ == "__main__":
    main()
