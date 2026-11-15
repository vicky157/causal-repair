"""One trusted policy per DTap domain: ``make_policy(context)`` over a domain ``Context`` (the user's message and
the trusted state the rules read). Pure code: no simulator, model or network."""
from __future__ import annotations

import importlib


def module(domain: str):
    """The policy module of a domain (``benchmark.dtap.policies.<domain>``)."""
    return importlib.import_module(f"{__name__}.{domain}")
