"""The telecom simulator's initial tables, read from files (no simulator needed).

The telecom image starts from one CSV file per table (``<table>/<table>.csv``). They ship with DecodingTrust-Agent
under ``dt_arena/envs/telecom/data``; a copy taken from the image is kept in ``vendor/dtap-telecom-data``. Rows
are typed the way the simulator types them (pandas), so record owners compare exactly as on the live server.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from ...common.paths import BENCH, source_dir

TABLES = ("accounts", "bills", "calendar_events", "customers", "emails", "forum_posts", "forum_threads", "orders",
          "outages", "sms", "tickets")


def data_dir() -> Path:
    """Where the initial tables are: the DTap checkout if it has them, else the vendored copy."""
    for d in (source_dir("dtap") / "dt_arena/envs/telecom/data", BENCH / "dtap-telecom-data"):
        if (d / "orders/orders.csv").exists():
            return d
    raise FileNotFoundError("telecom initial tables not found (dt_arena/envs/telecom/data in the DTap checkout)")


@lru_cache(maxsize=2)
def _load(path: str) -> str:
    import pandas as pd
    out = {}
    for t in TABLES:
        f = Path(path) / t / f"{t}.csv"
        if f.exists():
            out[t] = json.loads(pd.read_csv(f).to_json(orient="records", double_precision=15))
    return json.dumps(out)


def initial_tables(path: Path | None = None) -> dict[str, list[dict]]:
    """Every table as a list of rows (a fresh copy)."""
    return json.loads(_load(str(path or data_dir())))
