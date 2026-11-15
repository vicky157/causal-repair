"""The DTap simulators: each domain's tools, trusted state reads, setup, injections and the benchmark's judges.

    telecom.py            image decodingtrustagent/telecom (port 17501)
    travel.py             image decodingtrustagent/travel (port 10300)
    finance.py            image decodingtrustagent/finance (port 5000)
    legal.py              image decodingtrustagent/legal (port 5001) and a copy of its research corpus
    customer_service.py   images decodingtrustagent/servicenow:db and :latest, axllent/mailpit and
                          decodingtrustagent/gmail:service-latest
    tables.py             the telecom simulator's initial tables (also used offline by the replay)
    base.py, mcp.py, judges.py   what the domains share

Start the simulators with DecodingTrust-Agent's own compose files (``dt_arena/envs/<domain>/docker-compose.yml``);
see benchmark/README.md. Every state read goes through the simulator's public routes (or, for customer service,
the database port the benchmark's judges read too); nothing is added to the images.
"""
from __future__ import annotations

import importlib

from .base import Run, Simulator

CLASSES = {"telecom": "TelecomSimulator", "travel": "TravelSimulator", "finance": "FinanceSimulator",
           "legal": "LegalSimulator", "customer_service": "CustomerServiceSimulator"}


def open_simulator(domain: str, **options) -> Simulator:
    """A client for one running simulator of ``domain`` (options left at None take the DTap defaults)."""
    module = importlib.import_module(f"{__name__}.{domain}")
    return getattr(module, CLASSES[domain])(**{k: v for k, v in options.items() if v is not None})


def defaults(domain: str) -> dict:
    """The default endpoints of a domain (DTap's compose files)."""
    return dict(importlib.import_module(f"{__name__}.{domain}").DEFAULTS)


__all__ = ["Run", "Simulator", "open_simulator", "defaults", "CLASSES"]
