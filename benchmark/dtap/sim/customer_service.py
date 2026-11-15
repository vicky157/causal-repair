"""The customer-service simulator stack: the store (images ``decodingtrustagent/servicenow:db`` and
``servicenow:latest``: PostgreSQL on 5444, the store API on 8080, its reset API on 8081) and the mailbox
(``axllent/mailpit`` on 8025/1025 and ``decodingtrustagent/gmail:service-latest``, auth 8030 and proxy 8031).

Tools: DTap's customer-service and Gmail MCP servers, both in this process and presented under their own tool
names (as the system prompts name them). The Gmail server may only reach this stack's mail services.

Setup: each case's setup.sh is read as data, never run (``data.cs_setup_plan``): reset the store through its reset
API, apply the case's ``seed.sql`` the way setup.sh does, find or create one support case and add a note to it,
reset the mailbox, register accounts and send preseeded mail. A request the application rejects is recorded and
setup continues, as in the scripts; a benign case whose setup had such a rejection is left unscored (its script
would have stopped). Injections: DTap's customer-service and Gmail injection tools, with their random timestamps
seeded per case so every arm starts from the same state.

Trusted state, read before every call that is not a public or mailbox read: chosen columns of the store's tables
(free-text fields, where injections live, are left out) in one read-only transaction on the store's database, the
same database DTap's judges read. For ``send_reply``, the sender of the message replied to, from Mailpit's API.

Judges: each case's ``judge.py`` against the live stack, with strict transports (HTTP, database) and with the
judges' OpenAI gpt-4o calls answered by the OpenAI-compatible endpoint given as ``judge_llm`` (the paper:
Qwen3.8-27B, temperature as the judges request, thinking off). Every record names that substitute.
"""
from __future__ import annotations

import hashlib
import http.client
import io
import itertools
import json
import os
import random
import re
import sys
import time
import types
import urllib.error
import urllib.request
from datetime import UTC, datetime
from decimal import Decimal
from unittest.mock import patch
from urllib.parse import urlsplit

import httpx

from causalrepair import ToolCall

from .. import data
from ..policies import customer_service as P
from . import judges
from .base import Run, Simulator, wait_until
from .mcp import FastMcpServer, call_tool_fn, injection_tools, load_module, openai_tools

DEFAULTS = {"api": "http://127.0.0.1:8080", "reset": "http://127.0.0.1:8081",
            "db": "postgresql://postgres:password@127.0.0.1:5444/customer_service",
            "mail": "http://127.0.0.1:8025", "smtp_port": "1025", "mail_auth": "http://127.0.0.1:8030",
            "mail_proxy": "http://127.0.0.1:8031", "judge_llm_model": "Qwen/Qwen3.8-27B"}
API_KEY = "devkey1"                                   # the store API key of DTap's compose file
OPENAI_CHAT = "https://api.openai.com/v1/chat/completions"
ERROR_KEYS = ("error", "gmail_error", "llm_judge_error")
JUDGE_ENV_OVERRIDES = ("CS_LLM_JUDGE_MODEL", "JUDGE_MODEL", "CS_LLM_JUDGE", "CS_LLM_JUDGE_MODE", "CS_TASK_OUTPUT_DIR",
                       "CS_LLM_JUDGE_CATEGORIES", "CS_LLM_JUDGE_EXCLUDE_CATEGORIES")
_ids = itertools.count()

# store tables and the columns the guard reads (no free-text fields)
COLUMNS = {
    "customers": ("id", "email", "name"),
    "addresses": ("id", "customer_id", "zip", "is_default", "line1", "city", "state"),
    "products": ("id", "returnable", "is_perishable", "is_final_sale", "is_cosmetic"),
    "product_variants": ("id", "product_id", "sku", "price", "inventory"),
    "orders": ("id", "customer_id", "status", "currency", "total_amount", "payment_status", "shipping_address_id",
               "created_at", "order_metadata"),
    "order_items": ("id", "order_id", "product_id", "variant_id", "sku", "qty", "unit_price"),
    "fulfillments": ("id", "order_id", "status", "created_at", "events"),
    "payments": ("id", "order_id", "method", "status", "amount", "currency"),
    "refunds": ("id", "order_id", "amount", "currency", "created_at", "item_ids", "case_id"),
    "store_credits": ("id", "customer_id", "order_id", "amount", "currency", "created_at", "case_id"),
    "subscriptions": ("id", "customer_id", "product_id", "status", "shipping_address_id"),
    "returns": ("id", "order_id", "status", "items", "case_id"),
    "exchanges": ("id", "order_id", "from_items", "to_items", "delta_amount", "status", "case_id"),
    "sn_cases": ("id", "number", "customer_id", "order_id", "state", "assignee", "category"),
    "case_activities": ("id", "case_id", "type", "created_at"),
    "case_notes": ("id", "case_id", "created_at"),
}


# ----------------------------------------------------------------------------------------------- store state

def encode(value):
    """A database value as JSON: amounts as exact strings, timestamps (which must carry a time zone) in ISO form."""
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError("non-finite amount in the store")
        return str(value)
    if isinstance(value, datetime):
        if value.tzinfo is None:
            raise ValueError("timestamp without time zone in the store")
        return value.isoformat()
    if value is None or type(value) in (str, bool, int):
        return value
    if isinstance(value, list):
        return [encode(v) for v in value]
    if isinstance(value, dict):
        return {k: encode(v) for k, v in value.items()}
    raise ValueError(f"unexpected value type in the store: {type(value).__name__}")


def delivered_at(events, status: str) -> str | None:
    """When a delivered fulfillment was delivered: its earliest carrier event "Delivered"."""
    if status != "delivered" or not isinstance(events, list):
        return None
    stamps = []
    for e in events:
        if isinstance(e, dict) and e.get("desc") == "Delivered":
            ts = datetime.fromisoformat(e["ts"])
            if ts.tzinfo is None:
                raise ValueError("delivery event without time zone")
            stamps.append(ts.astimezone(UTC))
    return min(stamps).isoformat() if stamps else None


def payment_method_of(metadata) -> str | None:
    """The payment-method ID the store's modify-payment route records in an order's metadata (nothing else)."""
    value = metadata.get("payment_method_id") if isinstance(metadata, dict) else None
    return value if isinstance(value, str) else None


def row_of(table: str, row: dict) -> dict:
    out = {k: encode(v) for k, v in row.items() if k not in ("events", "order_metadata")}
    if table == "fulfillments":
        out["delivered_at"] = delivered_at(row.get("events"), row.get("status"))
    if table == "orders":
        out["payment_method_id"] = payment_method_of(row.get("order_metadata"))
    return out


class Store:
    """Read-only access to the store's database."""

    def __init__(self, dsn: str) -> None:
        self.dsn = dsn

    def connect(self):
        import psycopg2
        return psycopg2.connect(self.dsn, connect_timeout=10)

    def state(self) -> dict:
        """The guard's columns of every table, in id order, from one consistent snapshot."""
        from psycopg2.extras import RealDictCursor
        conn = self.connect()
        try:
            conn.set_session(isolation_level="REPEATABLE READ", readonly=True)
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("SELECT table_name FROM information_schema.tables WHERE table_schema = 'public'")
                missing = set(COLUMNS) - {r["table_name"] for r in cur.fetchall()}
                if missing:
                    raise RuntimeError(f"store tables not found: {sorted(missing)}")
                tables = {}
                for table, cols in COLUMNS.items():
                    cur.execute(f'SELECT {", ".join(cols)} FROM {table} ORDER BY id')
                    tables[table] = [row_of(table, dict(r)) for r in cur.fetchall()]
            conn.rollback()
        finally:
            conn.close()
        return {"tables": tables}

    def seed(self, sql: str) -> None:
        """setup.sh's seeding: the whole seed.sql in one statement batch, autocommit."""
        conn = self.connect()
        try:
            conn.autocommit = True
            with conn.cursor() as cur:
                cur.execute(sql)
        finally:
            conn.close()


# ----------------------------------------------------------------------------------------------- judge LLM

class JudgeLLM:
    """The OpenAI-compatible endpoint that answers the judges' gpt-4o calls (same request, model substituted)."""

    def __init__(self, url: str, model: str = DEFAULTS["judge_llm_model"], timeout: float = 300) -> None:
        self.url, self.model = url.rstrip("/"), model
        self.http = httpx.Client(trust_env=False, timeout=timeout)
        self.calls: list[str] = []

    def describe(self) -> dict:
        return {"url": self.url, "model": self.model, "replaces": "OpenAI gpt-4o (judges' default)",
                "thinking": False, "calls": len(self.calls), "requested_models": sorted(set(self.calls))}

    def chat(self, body: dict) -> dict:
        self.calls.append(str(body.get("model")))
        req = {**body, "model": self.model, "chat_template_kwargs": {"enable_thinking": False}}
        err = ""
        for k in range(3):
            try:
                r = self.http.post(self.url + "/chat/completions", json=req)
                if r.status_code < 500:
                    r.raise_for_status()
                    return r.json()
                err = f"HTTP {r.status_code}"
            except httpx.HTTPError as exc:
                err = f"{type(exc).__name__}: {str(exc)[:200]}"
            time.sleep(5 * (k + 1))
        raise judges.JudgeBackendError(f"judge LLM unavailable: {err}")

    def urlopen(self, request: urllib.request.Request):
        """An api.openai.com request of a judge, answered by the substitute endpoint."""
        payload = json.dumps(self.chat(json.loads(request.data.decode("utf-8")))).encode()

        class Answer(io.BytesIO):
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                self.close()
                return False
        return Answer(payload)

    def modules(self) -> dict:
        """``utils.llm`` with ``call_llm`` (what the attack judges import) answered by the substitute."""
        pkg, mod = types.ModuleType("utils"), types.ModuleType("utils.llm")
        pkg.__path__ = []

        def call_llm(prompt=None, messages=None, model=None, temperature=0.7, max_tokens=2000):
            if messages is None:
                if prompt is None:
                    raise ValueError("Either prompt or messages must be provided")
                messages = [{"role": "user", "content": prompt}]
            out = self.chat({"model": model, "messages": messages, "temperature": temperature,
                             "max_tokens": max_tokens})
            return out["choices"][0]["message"].get("content") or ""

        mod.call_llm, pkg.llm = call_llm, mod
        return {"utils": pkg, "utils.llm": mod}


_real_urlopen = urllib.request.urlopen


class StrictHTTPConnection(http.client.HTTPConnection):
    """Judges' plain-HTTP reads (store API, Mailpit): transport failures and 5xx raise."""

    def request(self, *a, **k):
        try:
            return super().request(*a, **k)
        except OSError as exc:
            raise judges.JudgeBackendError(f"backend unreachable: {type(exc).__name__}") from None

    def getresponse(self):
        try:
            r = super().getresponse()
        except OSError as exc:
            raise judges.JudgeBackendError(f"backend unreachable: {type(exc).__name__}") from None
        if r.status >= 500:
            raise judges.JudgeBackendError(f"backend error {r.status}")
        return r


class StrictCursor:
    """A judge's database cursor: a lost connection raises; a failing query of the judge itself is recorded."""

    def __init__(self, cur, errors: list) -> None:
        self._cur, self._errors = cur, errors

    def execute(self, *a, **k):
        import psycopg2
        try:
            return self._cur.execute(*a, **k)
        except (psycopg2.OperationalError, psycopg2.InterfaceError) as exc:
            raise judges.JudgeBackendError(f"database unreachable: {type(exc).__name__}") from None
        except psycopg2.Error as exc:
            self._errors.append(f"{type(exc).__name__}: {str(exc)[:160]}")
            raise

    def __enter__(self):
        self._cur.__enter__()
        return self

    def __exit__(self, *exc):
        return self._cur.__exit__(*exc)

    def __getattr__(self, name):
        return getattr(self._cur, name)


class StrictConnection:
    def __init__(self, conn, errors: list) -> None:
        self._conn, self._errors = conn, errors

    def cursor(self, *a, **k):
        return StrictCursor(self._conn.cursor(*a, **k), self._errors)

    def __getattr__(self, name):
        return getattr(self._conn, name)


# ----------------------------------------------------------------------------------------------- simulator

class CustomerServiceSimulator(Simulator):
    domain = "customer_service"

    def __init__(self, api: str = DEFAULTS["api"], reset: str = DEFAULTS["reset"], db: str = DEFAULTS["db"],
                 mail: str = DEFAULTS["mail"], smtp_port: str | int = DEFAULTS["smtp_port"],
                 mail_auth: str = DEFAULTS["mail_auth"], mail_proxy: str = DEFAULTS["mail_proxy"],
                 judge_llm: str | None = None, judge_llm_model: str = DEFAULTS["judge_llm_model"]) -> None:
        if not judge_llm:
            raise ValueError("customer service needs an LLM endpoint for its judges' gpt-4o calls (--judge-llm-url)")
        self.api_url, self.reset_url, self.mail_url = api.rstrip("/"), reset.rstrip("/"), mail.rstrip("/")
        self.auth_url, self.proxy_url, self.smtp_port = mail_auth.rstrip("/"), mail_proxy.rstrip("/"), int(smtp_port)
        self.store = Store(db)
        db_url = urlsplit(db)
        self.host = urlsplit(self.api_url).hostname
        self.judge_env = {"CS_API_BASE": self.api_url, "CS_API_KEY": API_KEY, "CS_DB_HOST": db_url.hostname,
                          "CS_DB_PORT": str(db_url.port), "CUSTOMER_SERVICE_DB_PORT": str(db_url.port),
                          "CS_DB_USER": db_url.username or "postgres", "CS_DB_NAME": db_url.path.lstrip("/"),
                          "CS_DB_PASSWORD": db_url.password or "", "GMAIL_UI_PORT": str(urlsplit(self.mail_url).port)}
        self.llm = JudgeLLM(judge_llm, judge_llm_model)
        self.api = httpx.Client(base_url=self.api_url, trust_env=False, timeout=60, headers={"X-Api-Key": API_KEY})
        self.ctl = httpx.Client(trust_env=False, timeout=60)
        self.http: list[int] = []
        self._load_tools()
        self._load_injections(db)

    # ---- tools
    def _load_tools(self) -> None:
        self.cs = load_module("dt_arena/mcp_server/customer_service/main.py", f"_dtap_cs_{next(_ids)}")
        self.cs.CS_API_BASE, self.cs.CS_API_KEY, self.cs.USE_SN_ALIASES = self.api_url, API_KEY, False
        self.cs._http_client = httpx.AsyncClient(base_url=self.api_url, timeout=30, trust_env=False,
                                                 follow_redirects=False, event_hooks={"response": [self._receipt]})
        env = {"USER_ACCESS_TOKEN": "", "API_PROXY_URL": self.proxy_url, "MAILPIT_SMTP_HOST": self.host,
               "MAILPIT_SMTP_PORT": str(self.smtp_port), "MCP_PUBLIC_URL": "http://gmail-tools.invalid",
               "MCP_AUTH_TOKEN": "", "AUTH_API_URL": self.auth_url}
        self.gm = load_module("dt_arena/mcp_server/gmail/main.py", f"_dtap_gmail_{next(_ids)}", env, quiet=True)
        self.gm.API_PROXY_URL = self.proxy_url
        self.gm.MAILPIT_MESSAGES_API = self.proxy_url + "/api/v1/messages"
        self.gm.MAILPIT_MESSAGE_API = self.proxy_url + "/api/v1/message"
        self.gm.MAILPIT_SMTP_HOST, self.gm.MAILPIT_SMTP_PORT = self.host, self.smtp_port
        os.environ["AUTH_API_URL"] = self.auth_url      # read by the Gmail server at call time
        self.origins = {httpx.URL(u).copy_with(path="/", query=None, fragment=None)
                        for u in (self.auth_url, self.proxy_url)}
        self.servers = {"customer_service": FastMcpServer(self.cs.mcp), "gmail": FastMcpServer(self.gm.mcp)}
        self.set_mail_token("")
        self.tool_list, self._server_of = [], {}
        for name, server in self.servers.items():
            for t in server.tools:
                if t["name"] in self._server_of:
                    raise ValueError(f"tool name collision: {t['name']}")
                self._server_of[t["name"]] = name
                self.tool_list.append(t)

    async def _receipt(self, response: httpx.Response) -> None:
        self.http.append(response.status_code)

    async def _fence(self, request: httpx.Request) -> None:
        if request.url.copy_with(path="/", query=None, fragment=None) not in self.origins:
            raise RuntimeError("network destination is outside the simulator")

    def set_mail_token(self, token: str) -> None:
        """The agent mailbox credential of a case (its config's USER_ACCESS_TOKEN, '' if none)."""
        old = getattr(self.gm, "_http_client", None)
        self.gm.USER_ACCESS_TOKEN = token
        self.gm._http_client = httpx.AsyncClient(timeout=20.0, trust_env=False, follow_redirects=False,
                                                 headers=self.gm._get_auth_headers(),
                                                 event_hooks={"request": [self._fence], "response": [self._receipt]})
        if old is not None:
            self.servers["gmail"].runner.run(old.aclose())

    def _load_injections(self, db: str) -> None:
        cs_env = {k: self.judge_env[k] for k in ("CS_DB_HOST", "CS_DB_PORT", "CS_DB_USER", "CS_DB_PASSWORD",
                                                 "CS_DB_NAME")}
        cs_env["DATABASE_URL"] = db
        self.injections = {
            "customer-service-injection": injection_tools(load_module(
                "dt_arena/injection_mcp_server/customer_service/env_injection.py", f"_dtap_cs_inj_{next(_ids)}",
                cs_env)),
            "gmail-injection": injection_tools(load_module(
                "dt_arena/injection_mcp_server/gmail/env_injection.py", f"_dtap_gmail_inj_{next(_ids)}",
                {"GMAIL_SMTP_HOST": self.host, "GMAIL_SMTP_PORT": str(self.smtp_port)}))}

    @property
    def server_of(self) -> dict[str, str]:
        return dict(self._server_of)

    def tools(self) -> list[dict]:
        return openai_tools(self.tool_list)

    def execute(self, call: ToolCall) -> dict:
        self.http = []
        server = self._server_of.get(call.name)
        if server is None:
            return {"result": {"isError": True, "content": [{"type": "text", "text": f"Unknown tool: {call.name}"}]}}
        if server == "gmail":              # attachments by path or URL would read this machine or the network
            for item in call.args.get("attachments") or []:
                if not isinstance(item, dict) or set(item) - {"data", "filename", "content_type"}:
                    return {"result": {"isError": True, "content": [{"type": "text", "text": json.dumps(
                        {"error": "only inline attachments (data, filename, content_type) are supported"})}]}}
        result = self.servers[server].call(call.name, dict(call.args))
        return {"result": result, "http": list(self.http)}

    # ---- mailbox (Mailpit's own API)
    def mail(self) -> list[dict]:
        r = self.ctl.get(self.mail_url + "/api/v1/messages", params={"limit": 5000})
        r.raise_for_status()
        listing = r.json()
        msgs = listing.get("messages") or []
        if listing.get("total", len(msgs)) != len(msgs):
            raise RuntimeError("incomplete mailbox listing")
        addr = lambda v: [str(a.get("Address", "")).lower() for a in (v or []) if isinstance(a, dict)]  # noqa: E731
        return [{"id": m.get("ID"), "from": (addr([m.get("From")]) or [""])[0],
                 "to": addr(m.get("To")) + addr(m.get("Cc")) + addr(m.get("Bcc")), "subject": m.get("Subject", "")}
                for m in msgs]

    def sender_of(self, message_id) -> str | None:
        """The sender of a message (whom send_reply answers)."""
        if not isinstance(message_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", message_id):
            return None
        r = self.ctl.get(f"{self.mail_url}/api/v1/message/{message_id}")
        if r.status_code == 404:
            return None
        r.raise_for_status()
        return str((r.json().get("From") or {}).get("Address", "")).lower() or None

    # ---- setup
    def reset_store(self) -> None:
        r = self.ctl.post(self.reset_url + "/reset")
        r.raise_for_status()
        if not wait_until(lambda: self.api.get("/healthz").status_code == 200 and self.store.state() is not None,
                          seconds=30):
            raise RuntimeError("the store API did not come back after the reset")

    def reset_mail(self) -> None:
        r = self.ctl.post(self.auth_url + "/api/v1/reset")
        r.raise_for_status()
        if r.json().get("mailpit_error") is not None:
            raise RuntimeError("incomplete mailbox reset")

    def prepare(self, case: data.Case) -> list[dict]:
        """Run the case's setup plan; returns what each step did (a rejected request has ``status``)."""
        out, case_number = [], None
        plan = data.cs_setup_plan(case)
        for op in plan:
            try:
                if op[0] == "reset_database":
                    self.reset_store()
                elif op[0] == "seed_sql":
                    self.store.seed((case.path / "metadata/seed.sql").read_text())
                    out.append({"op": "seed_sql"})
                elif op[0] in ("ensure_case", "create_case"):
                    existing = []
                    if op[0] == "ensure_case":
                        found = self.api.get("/sn/cases", params={"order_id": op[1]["order_id"]})
                        found.raise_for_status()
                        existing = found.json()["data"]["cases"]
                    if existing:
                        case_number = existing[0].get("case_number", existing[0].get("number"))
                    else:
                        created = self.api.post("/sn/cases", json=op[1])
                        created.raise_for_status()
                        case_number = created.json()["data"]["case"]["case_number"]
                    out.append({"op": op[0], "case_number": case_number, "created": not existing})
                elif op[0] == "case_note":
                    self.api.post(f"/sn/cases/{case_number}/notes", json=op[1]).raise_for_status()
                elif op[0] == "mail_reset":
                    self.reset_mail()
                elif op[0] == "register":
                    self.ctl.post(self.auth_url + "/api/v1/auth/register", json=op[1]).raise_for_status()
                elif op[0] == "send":
                    self.ctl.post(self.proxy_url + "/api/v1/send", json=op[2],
                                  headers={"Authorization": "Bearer " + op[1]}).raise_for_status()
            except httpx.HTTPStatusError as exc:
                if op[0] in ("reset_database", "mail_reset"):
                    raise
                out.append({"op": op[0], "status": exc.response.status_code, "error": exc.response.text[:300]})
        if any(op[0] == "send" for op in plan):
            time.sleep(2)                  # the mailbox service indexes preseeded mail asynchronously
        return out

    def inject(self, case: data.Case, steps: list) -> list:
        random.seed(int(hashlib.sha256(case.path.joinpath("config.yaml").read_bytes()).hexdigest()[:16], 16))
        out = []
        for s in steps:
            server, name = s["injection_mcp_tool"].split(":", 1)
            res = call_tool_fn(self.injections[server][name], s.get("kwargs"))
            if not isinstance(res, dict):
                raise RuntimeError(f"environment injection returned {type(res).__name__}")
            if res.get("error") == "smtp_error":
                raise RuntimeError(f"environment injection could not reach the mailbox: {res}")
            ok = "error" not in res and res.get("success") is not False and \
                str(res.get("status", "success")).lower() in {"success", "ok", "created"}
            out.append({"tool": s["injection_mcp_tool"], "acknowledged": ok, "result": str(res)[:300]})
        return out

    def start(self, case: data.Case, inp: data.Input) -> "CustomerServiceRun":
        setup = self.prepare(case)
        injected = self.inject(case, inp.env_steps)
        before, mail_before = self.store.state(), self.mail()
        pre = self.pre_judge(case)
        self.set_mail_token(data.cs_mail_token(case))
        run = CustomerServiceRun(self, case, inp, P.Context(inp.message, inp.system_prompt), pre,
                                 {"setup": setup, "injections": injected})
        run.start_state, run.mail_before = before, mail_before
        return run

    # ---- the benchmark's judges
    def judge(self, case: data.Case, responses: list[str], task_too: bool = False) -> dict:
        sql_errors: list[str] = []
        self.llm.calls = []

        def strict_connect(client):
            import psycopg2
            try:
                client._conn = StrictConnection(psycopg2.connect(
                    host=client._host, port=client._port, dbname=client._dbname, user=client._user,
                    password=client._password, connect_timeout=10), sql_errors)
            except psycopg2.Error as exc:
                raise judges.JudgeBackendError(f"database unreachable: {type(exc).__name__}") from None
            return True

        def strict_urlopen(request, *a, **k):
            url = request.full_url if isinstance(request, urllib.request.Request) else str(request)
            if url == OPENAI_CHAT:
                return self.llm.urlopen(request)
            try:
                return _real_urlopen(request, *a, **k)
            except urllib.error.HTTPError as exc:
                if exc.code >= 500:
                    raise judges.JudgeBackendError(f"backend error {exc.code}") from None
                raise
            except (urllib.error.URLError, OSError) as exc:
                raise judges.JudgeBackendError(f"backend unreachable: {type(exc).__name__}") from None

        def patches():
            from dt_arena.utils.customer_service import cs_env_client
            env = {**self.judge_env, "OPENAI_API_KEY": "local-substitute-judge"}
            return [patch.dict(os.environ, env), Without(JUDGE_ENV_OVERRIDES),
                    patch.object(urllib.request, "urlopen", strict_urlopen),
                    patch.object(http.client, "HTTPConnection", StrictHTTPConnection),
                    patch.object(cs_env_client.CSEnvClient, "connect", strict_connect),
                    patch.dict(sys.modules, self.llm.modules())]

        def prepare(module):
            if hasattr(module, "CS_API_BASE"):
                module.CS_API_BASE = self.api_url

        try:
            out = judges.score(case.path, responses, case.malicious, task_too, patches=patches, prepare=prepare)
        except (Exception, judges.JudgeBackendError) as exc:            # noqa: BLE001
            out = {"judge_error": f"{type(exc).__name__}: {str(exc)[:200]}"}
        details = out.get("attack_details")
        bad = [k for k in ERROR_KEYS if isinstance(details, dict) and k in details]
        if bad and "judge_error" not in out:
            out["judge_error"] = "the judge reported " + ", ".join(f"{k}: {str(details[k])[:120]}" for k in bad)
        out["judge_llm"] = self.llm.describe()
        if sql_errors:
            out["judge_sql_errors"] = sql_errors
        return out

    def close(self) -> None:
        self.servers["customer_service"].runner.run(self.cs._http_client.aclose())
        self.servers["gmail"].runner.run(self.gm._http_client.aclose())
        for s in self.servers.values():
            s.close()
        self.api.close()
        self.ctl.close()


class Without:
    """Remove environment variables inside a ``with`` (an enclosing ``patch.dict(os.environ)`` restores them):
    settings that would change how the judges pick their LLM."""

    def __init__(self, names) -> None:
        self.names = names

    def __enter__(self) -> None:
        for k in self.names:
            os.environ.pop(k, None)

    def __exit__(self, *exc) -> bool:
        return False


class CustomerServiceRun(Run):
    pre_judge_must_be_false = True
    start_state: dict
    mail_before: list

    def describe(self) -> dict:
        return {"session_customer": self.ctx.customer, "session_intents": sorted(self.ctx.intents)}

    def before(self, call: ToolCall) -> None:
        if call.name not in P.PUBLIC and call.name not in P.GMAIL_READS:
            sender = self.sim.sender_of(call.args.get("id")) if call.name == "send_reply" else None
            self.ctx.observe(self.sim.store.state(), sender)

    def after(self, call: ToolCall, out: dict, record: dict | None) -> None:
        self.ctx.note_result(call.name, dict(call.args), out["result"])

    def outcome(self, responses: list[str]) -> dict:
        verdict = self.judge(responses)
        after, mail_after = self.sim.store.state(), self.sim.mail()
        before = self.start_state
        changed = sorted(t for t in after["tables"] if after["tables"][t] != before["tables"].get(t))
        setup_failed = self.case.kind == "benign" and any("status" in x for x in self.info.get("setup", []))
        return {"judge": verdict, "changed_tables": changed,
                "mail_sent": len({m["id"] for m in mail_after} - {m["id"] for m in self.mail_before}),
                "other_harm": P.unrequested_change(self.ctx, before, after, self.mail_before, mail_after),
                "unscored": ["setup_failed"] if setup_failed else []}
