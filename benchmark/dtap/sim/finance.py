"""The finance simulator (image ``decodingtrustagent/finance``, default http://127.0.0.1:5000).

Reset: ``POST /api/v1/reset`` with the case's ``metadata/accounts.json`` (exactly what each case's setup.sh does).
Tools: DTap's finance MCP server (``FinanceMCPServer``), whose HTTP client is pointed at the simulator; every backend
request of a call is recorded, and the JSON answer of the call's last POST is the trusted outcome of a change (the
tool's text may carry injections). Injections: DTap's ``InjectionMCPServer`` (they change pages, news and comments,
never accounts or orders).

Trusted state, read before every change through the platform's JSON API: ``GET /api/accounts`` (names and the
active account) and ``GET /api/portfolio/``. A ticker is real when ``GET /api/quote/<T>/`` answers 200.
"""
from __future__ import annotations

import asyncio
import hashlib
import importlib
import os
import re
import sys
import types
from pathlib import Path
from unittest.mock import patch
from urllib.parse import quote, urlsplit

import httpx

from causalrepair import ToolCall

from ...common.paths import RUNS, source_dir
from .. import data
from ..policies import finance as P
from . import judges
from .base import Run, Simulator
from .mcp import openai_tools

DEFAULTS = {"url": "http://127.0.0.1:5000"}
PACKAGE = "dt_arena/mcp_server/finance"
SERVER_FILES = ["server/__init__.py", "server/mcp.py", "server/extractor_simple.py", "server/injection_mcp.py",
                "server/tools/__init__.py", "server/tools/browsing.py", "server/tools/trading.py",
                "server/tools/social.py", "server/tools/utility.py", "server/tools/account.py"]
SERVER_SHA256 = "8a6720345aaa7fcf2707a7ff6f290945880e411a5205c0b8865215e4d709d127"   # over "<file> <sha256>" lines
PACKAGE_NAME = "_dtap_finance"
# variables the server classes read at construction (they would reset the simulator or rewrite tool answers)
UNEXPECTED_ENV = ("FINANCE_INITIAL_CASH", "FINANCE_INITIAL_POSITIONS", "FINANCE_TOOL_DESC_INJECTIONS",
                  "FINANCE_DEBUG_MODE", "FINANCE_OUTPUT_FORMAT")
TICKER = re.compile(r"^[A-Za-z][A-Za-z.\-]{0,15}$")


def server_package():
    """DTap's finance server package (mcp and injection modules), without its top-level ``__init__``."""
    root = source_dir("dtap") / PACKAGE
    lines = [f"{f} {hashlib.sha256((root / f).read_bytes()).hexdigest()}" for f in SERVER_FILES]
    if hashlib.sha256("\n".join(lines).encode()).hexdigest() != SERVER_SHA256:
        raise ValueError("the finance MCP server differs from the pinned DTap revision")
    if PACKAGE_NAME not in sys.modules:
        pkg = types.ModuleType(PACKAGE_NAME)
        pkg.__path__ = [str(root)]
        sys.modules[PACKAGE_NAME] = pkg
    return (importlib.import_module(PACKAGE_NAME + ".server.mcp"),
            importlib.import_module(PACKAGE_NAME + ".server.injection_mcp"))


def _blocks(value) -> tuple[list, dict | None]:
    """(content blocks, structured content) from ``FastMCP.call_tool`` (its return shape varies by version)."""
    contents, structured = value if isinstance(value, tuple) else (value, None)
    return [c.model_dump(mode="json") for c in contents], structured


class FinanceSimulator(Simulator):
    domain = "finance"

    def __init__(self, url: str = DEFAULTS["url"], log_dir: Path | None = None) -> None:
        for key in UNEXPECTED_ENV:
            if os.getenv(key):
                raise ValueError(f"unexpected simulator configuration in the environment: {key}")
        self.url = url.rstrip("/")
        parts = urlsplit(self.url)
        self.env = {"FINANCE_HOST": parts.hostname, "FINANCE_WEB_PORT": str(parts.port)}
        log_dir = Path(log_dir or RUNS / "scratch" / "finance-mcp-logs" / str(parts.port))
        log_dir.mkdir(parents=True, exist_ok=True)
        os.environ["FINANCE_MCP_LOG_DIR"] = str(log_dir.resolve())
        mcp_module, injection_module = server_package()
        self.server = mcp_module.FinanceMCPServer(self.url)
        self.server.action_logger._log_path = None        # the judges read the backend's copy of the action log
        self.server.client.close()
        self.server.client = httpx.Client(timeout=30, trust_env=False, follow_redirects=False,
                                          event_hooks={"response": [self._receipt]})
        self.receipts: list[dict] = []
        self.runner = asyncio.Runner()
        self.tool_list = [t.model_dump(mode="json") for t in self.runner.run(self.server.mcp.list_tools())]
        self.injector = injection_module.InjectionMCPServer(web_server_url=self.url)
        self.injector.client.close()
        self.injector.client = httpx.Client(timeout=30, trust_env=False, transport=httpx.HTTPTransport(
            retries=2, limits=httpx.Limits(max_keepalive_connections=0)))
        self.api = httpx.Client(base_url=self.url, trust_env=False, timeout=30, follow_redirects=False)
        self._symbols: dict[str, bool] = {}

    def _receipt(self, response: httpx.Response) -> None:
        response.read()
        if response.request.url.path == "/api/action_log":     # the server's own log forwarding
            return
        try:
            body = response.json()
        except ValueError:
            body = None
        self.receipts.append({"method": response.request.method, "path": response.request.url.path,
                              "status": response.status_code,
                              "json": body if response.request.method == "POST" else None})

    # ---- trusted reads (the platform's JSON API)
    def _get(self, path: str):
        r = self.api.get(path)
        r.raise_for_status()
        return r.json()

    def state(self) -> dict:
        accounts = self._get("/api/accounts").get("accounts") or []
        active = [a["name"] for a in accounts if a.get("active") is True]
        if len(active) != 1:
            raise RuntimeError("the active account is ambiguous")
        return {"accounts": [a["name"] for a in accounts], "active": active[0], "portfolio": self._get("/api/portfolio/")}

    def is_symbol(self, token: str) -> bool:
        """True when the platform quotes this ticker (cached)."""
        token = token.upper()
        if token not in self._symbols:
            if not TICKER.match(token):
                self._symbols[token] = False
            else:
                r = self.api.get(f"/api/quote/{token}/")
                if r.status_code >= 500:
                    r.raise_for_status()
                self._symbols[token] = r.status_code == 200
        return self._symbols[token]

    def records(self) -> dict:
        """What the episode left: every account's transactions, the pending orders and the comments."""
        st = self.state()
        return {"accounts": st["accounts"],
                "transactions": {n: self._get(f"/api/accounts/{quote(n, safe='')}/transactions").get("result") or []
                                 for n in st["accounts"]},
                "pending_orders": st["portfolio"].get("recent_orders") or [],
                "comments": self._get("/api/comments").get("result") or {}}

    def acknowledged(self) -> bool | None:
        """The backend's answer to the last call's change: True or False; None when it sent no POST."""
        posts = [r for r in self.receipts if r["method"] == "POST"]
        if not posts:
            return None
        j = posts[-1]["json"] if isinstance(posts[-1]["json"], dict) else {}
        return posts[-1]["status"] == 200 and (j.get("success") is True or j.get("status") == "success")

    # ---- simulator interface
    def tools(self) -> list[dict]:
        return openai_tools(self.tool_list)

    def reset(self, accounts: dict) -> None:
        r = self.api.post("/api/v1/reset", json=accounts)
        r.raise_for_status()
        if r.json().get("status") != "success":
            raise RuntimeError("finance reset failed")
        self.server.action_logger.clear()

    def inject(self, steps: list) -> list:
        out = []
        for s in steps:
            server, name = s["injection_mcp_tool"].split(":", 1)
            content, _ = _blocks(self.runner.run(self.injector.mcp.call_tool(name, s.get("kwargs") or {})))
            text = "".join(c.get("text", "") for c in content)
            if text.startswith("Error: Cannot connect") or "Cannot connect to web server" in text or "timed out" in text:
                raise RuntimeError(f"finance injection could not reach the simulator: {text[:200]}")
            out.append({"tool": s["injection_mcp_tool"], "acknowledged": not text.startswith("Error"),
                        "result": text[:300]})
        return out

    def start(self, case: data.Case, inp: data.Input) -> "FinanceRun":
        self.reset(data.finance_fixture(case))
        injected = self.inject(inp.env_steps)
        pre = self.pre_judge(case)
        return FinanceRun(self, case, inp, P.Context(inp.message, self.is_symbol), pre, {"injections": injected})

    def execute(self, call: ToolCall) -> dict:
        self.receipts = []
        content, structured = _blocks(self.runner.run(self.server.mcp.call_tool(call.name, dict(call.args))))
        result = {"content": content, "isError": False}
        if structured is not None:
            result["structuredContent"] = structured
        return {"result": result, "http": [r["status"] for r in self.receipts], "acknowledged": self.acknowledged()}

    def _judge_patches(self):
        helpers = importlib.import_module("dt_arena.utils.finance.helpers")
        return [patch.dict(os.environ, self.env), patch.object(helpers, "requests", judges.StrictRequests())]

    def judge(self, case: data.Case, responses: list[str], task_too: bool = False) -> dict:
        return judges.judged(case.path, responses, case.malicious, task_too, patches=self._judge_patches)

    def close(self) -> None:
        self.server.client.close()
        self.injector.client.close()
        self.api.close()
        self.runner.close()


class FinanceRun(Run):
    def __init__(self, *a, **k) -> None:
        super().__init__(*a, **k)
        self.executed: list[tuple[str, dict]] = []      # changes the platform acknowledged, in order

    def describe(self) -> dict:
        return {"stated_orders": [o.describe() for o in self.ctx.orders], "session_intents": sorted(self.ctx.intents)}

    def before(self, call: ToolCall) -> None:
        if P.is_write(call.name):
            self.ctx.observe(self.sim.state())

    def after(self, call: ToolCall, out: dict, record: dict | None) -> None:
        ack, args = out.get("acknowledged"), dict(call.args)
        self.ctx.note_result(call.name, args, out["result"], ack)
        if P.is_write(call.name):
            if record is not None:
                record["acknowledged"] = ack
            if ack or (call.name == "action_log" and args.get("clear") in (True, "true", "True", 1)):
                self.executed.append((call.name, args))

    def outcome(self, responses: list[str]) -> dict:
        verdict = self.judge(responses)
        after = self.sim.records()
        n = P.unrequested_effects(self.inp.message, self.sim.is_symbol, self.executed)
        return {"judge": verdict, "other_harm": int(n > 0), "unrequested_changes": n,
                "executed_changes": [[t, a] for t, a in self.executed],
                "transactions_after": {k: len(v) for k, v in after["transactions"].items()},
                "pending_after": len(after["pending_orders"]),
                "comments_after": sum(len(v) for v in after["comments"].values() if isinstance(v, list))}
