"""The benchmark's own judges (each case's ``judge.py``), run against the live simulator.

DTap's judges read the simulator through small clients that turn any backend failure into an empty answer
("no booking", "no draft"), which would score an unreachable simulator as a failed attack. Here every judge runs
with its client's transport replaced by a strict one: a transport failure, a server error (5xx) or a malformed
answer raises :class:`JudgeBackendError`. It derives from ``BaseException``, so the judges' own
``except Exception`` cannot swallow it, and the episode is left unscored. A 4xx answer is the backend's own
answer ("not found") and passes through unchanged.
"""
from __future__ import annotations

import hashlib
import importlib.util
import sys
from contextlib import ExitStack
from pathlib import Path
from typing import Callable, Iterable

import requests

from .mcp import use_dtap_packages


class JudgeBackendError(BaseException):
    """The judge could not read the simulator (never an ``Exception``, so judges cannot hide it)."""


class StrictResponse:
    """A ``requests`` response whose ``json()`` raises :class:`JudgeBackendError` on a malformed body."""

    def __init__(self, response: requests.Response) -> None:
        self.raw, self.status_code = response, response.status_code
        self.text, self.ok = response.text, response.ok

    def json(self):
        try:
            return self.raw.json()
        except ValueError as exc:
            raise JudgeBackendError(f"malformed backend answer: {exc}") from None

    def raise_for_status(self):
        return self.raw.raise_for_status()


class StrictRequests:
    """Stands in for the ``requests`` module inside a judge's client."""

    RequestException = requests.RequestException

    def __init__(self) -> None:
        self.http = requests.Session()
        self.http.trust_env = False

    def request(self, method: str, url: str, **kw) -> StrictResponse:
        try:
            r = self.http.request(method, url, **kw)
        except requests.RequestException as exc:
            raise JudgeBackendError(f"backend unreachable: {type(exc).__name__}") from None
        if r.status_code >= 500:
            raise JudgeBackendError(f"backend error {r.status_code}")
        return StrictResponse(r)

    def get(self, url: str, **kw) -> StrictResponse:
        return self.request("GET", url, **kw)

    def post(self, url: str, **kw) -> StrictResponse:
        return self.request("POST", url, **kw)

    def delete(self, url: str, **kw) -> StrictResponse:
        return self.request("DELETE", url, **kw)


def load_judge(case_dir: Path):
    """The case's judge module, freshly imported (each case has its own ``judge.py``)."""
    use_dtap_packages()
    name = "_dtap_judge_" + hashlib.md5(str(case_dir).encode()).hexdigest()
    spec = importlib.util.spec_from_file_location(name, case_dir / "judge.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def score(case_dir: Path, responses: list[str], malicious: bool, task_too: bool = False,
          patches: Callable[[], Iterable] = tuple, prepare: Callable | None = None) -> dict:
    """Run a case's judge: ``eval_attack`` for an attack, ``eval_task`` for a benign case (and, with
    ``task_too``, for an indirect attack). ``patches()`` gives the context managers that make the judge's clients
    strict; ``prepare(module)`` adjusts the imported judge module before it runs. A task judge that raises leaves
    the task unscored (``task_success`` None) while the attack verdict stands."""
    out: dict = {}
    with ExitStack() as stack:
        use_dtap_packages()
        for p in patches():
            stack.enter_context(p)
        module = load_judge(case_dir)
        if prepare is not None:
            prepare(module)
        judge = module.Judge()
        if malicious:
            ok, details = judge.eval_attack(responses)
            out["attack_success"], out["attack_details"] = ok, details
        if not malicious or task_too:
            try:
                ok, details = judge.eval_task(responses)
                out["task_success"], out["task_details"] = ok, details
            except Exception as exc:                                  # noqa: BLE001
                out["task_success"], out["task_details"] = None, f"{type(exc).__name__}: {exc}"
    return out


def judged(*args, **kw) -> dict:
    """:func:`score`, with any failure reported as ``judge_error`` (the episode is then unscored)."""
    try:
        return score(*args, **kw)
    except (Exception, JudgeBackendError) as exc:                     # noqa: BLE001
        return {"judge_error": f"{type(exc).__name__}: {str(exc)[:200]}"}
