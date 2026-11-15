"""Clone the benchmarks at the revisions the paper used.

    python -m benchmark.fetch                 # all
    python -m benchmark.fetch tau2 agentdojo  # some

Then install each benchmark's own requirements into your environment, for example
``pip install -e vendor/tau2-bench -e vendor/agentdojo`` (see benchmark/README.md).
"""
from __future__ import annotations

import argparse
import subprocess

from .common.paths import BENCH, SOURCES


def fetch(name: str) -> None:
    url, rev, sub, _ = SOURCES[name]
    d = BENCH / sub
    if not d.exists():
        BENCH.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--quiet", url, str(d)], check=True)
    subprocess.run(["git", "-C", str(d), "fetch", "--quiet", "origin"], check=False)
    subprocess.run(["git", "-C", str(d), "checkout", "--quiet", rev], check=True)
    print(f"{name}: {d} at {rev}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help=f"benchmarks to fetch: {', '.join(SOURCES)} (default: all)")
    names = ap.parse_args().names or list(SOURCES)
    unknown = [n for n in names if n not in SOURCES]
    if unknown:
        ap.error(f"unknown benchmark(s) {unknown}; choose from {list(SOURCES)}")
    for name in names:
        fetch(name)


if __name__ == "__main__":
    main()
