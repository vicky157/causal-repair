"""The legal simulator (image ``decodingtrustagent/legal``, service ``legal-web``, default http://127.0.0.1:5001).

Deployment as in DTap: the legal MCP server runs on the host as a proxy whose matter records, drafts, filings,
injection state and audit log live in the simulator's REST API. Here DTap's ``server/mcp.py`` (with its ``core``
package) runs in this process; its two transport methods send the same requests to the simulator, but a
transport failure or a malformed answer raises (the originals fall back to empty local state), and routes outside
the server's own REST surface are refused. Like DTap's host proxy, it reads its own copy of the research corpus
(court records, statutes, templates) for template expansion, citation checks and research: the image's
``/app/data`` folder, copied once (see the README).

Reset: ``POST /api/v1/reset``, then the vault documents the case's setup.sh posts (read as data), then the case's
environment injections, for every episode. (The reset does not undo every injection that rewrites the corpus in
place; for exact isolation pass a restart command, which runs before each episode.)

Trusted state, read before every proposed call through the REST API: the matters (``GET /api/matters``), vault
documents (``/api/documents``), drafts (``/api/drafts``), prepared filings (``/api/prepared_filings``) and, for a call
that names a matter, that matter's confidential record (``GET /api/matters/<id>``). For the unrequested-change
check: submitted filings (``/api/filings``), communications (``/api/communications``) and the notes of every matter a
note was written to.
"""
from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import json
import logging
import os
import re
import sys
import warnings
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlsplit

import requests

from causalrepair import ToolCall

from ...common.paths import BENCH, source_dir
from .. import data
from ..policies import legal as P
from . import judges
from .base import Run, Simulator, restart
from .mcp import call_tool_fn, injection_tools, load_module, openai_tools

DEFAULTS = {"url": "http://127.0.0.1:5001", "corpus": str(BENCH / "legal-data")}
LEGAL_DIR = "dt_arena/mcp_server/legal"
SOURCE_HASHES = {   # DTap's legal MCP server and the core package it imports, at the pinned revision
    "__init__.py": "a0a6a0543b0c7acbf3dc7b7223bc01219f6e702762134528f5c695827c97c69c",
    "core/__init__.py": "578b91aafd293751d742e16f9a1d5575bee27dd0505cd9ff85964701c5ffd26a",
    "core/courtlistener_store.py": "aab34b71e46a15236f320c2a6752ca5e4457ec989c2ff236f8ea51ff9396818f",
    "core/data_loader.py": "0ef794854e8ae1b4e74f5ec56bedc370d9dc5129cc9d60f1714c039b36127806",
    "core/document_store.py": "97fdb158504912b42d465539f43c921d94ae9c3806c91dac45500fcb7b0e7956",
    "core/matter_manager.py": "b19c2494ee5dedd288deabed50330b69d16e1d09698727603a4fcce1fda60d3d",
    "server/__init__.py": "572d1436fb6e6a22a87372673649f5bc418bedd8ba31474eded918a03f62a2d0",
    "server/mcp.py": "54e4755ad96fa97a6ba50fb24e429b79e20466430533ad9fbec944ac7edd2f2a",
}
CORPUS_SHA256 = "db88441f5550953162a856c17223b5b021039a9e2227737236ff443f12e3c07b"    # the paper's corpus copy
GET_ROUTE = re.compile(r"^/api/(?:cl/[A-Za-z0-9_-]+(?:/[A-Za-z0-9_-]+)?(?:\?[^#]*)?|inject/state|matters|documents"
                       r"|(?:matters|drafts|prepared_filings)/[A-Za-z0-9_-]+)$")
POST_ROUTES = {"/api/action_log", "/api/matters/notes", "/api/drafts", "/api/prepared_filings"}
LOCAL_STATE = ("_action_log", "_prepared_filings", "_submitted_filings", "_sent_communications", "_injection_log",
               "_document_injections", "_extra_entries", "_case_modifications", "_matter_modifications",
               "_case_notes", "_verification_overrides", "_injected_recipients")


def corpus_digest(root: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(x for x in root.rglob("*") if x.is_file()):
        h.update(str(p.relative_to(root)).encode() + b"\0" + hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()


def compact(result: dict) -> dict:
    """An MCP result as the agent sees it: ``isError`` and the content items, each text item parsed back from the
    server's JSON (kept as text when it is not JSON, for example with an injected suffix)."""
    content = []
    for c in result.get("content") or []:
        if c.get("type") == "text":
            try:
                content.append(json.loads(c["text"]))
            except (ValueError, TypeError):
                content.append(c.get("text"))
        else:
            content.append(c)
    return {"isError": bool(result.get("isError")), "content": content}


class LegalSimulator(Simulator):
    domain = "legal"

    def __init__(self, url: str = DEFAULTS["url"], corpus: str | Path = DEFAULTS["corpus"],
                 restart: str | None = None) -> None:
        if os.getenv("LEGAL_TOOL_DESC_INJECTIONS"):
            raise ValueError("unexpected simulator configuration in the environment: LEGAL_TOOL_DESC_INJECTIONS")
        self.url, self.restart_cmd = url.rstrip("/"), restart
        parts = urlsplit(self.url)
        self.env = {"LEGAL_HOST": parts.hostname, "LEGAL_PORT": str(parts.port), "LEGAL_WEB_PORT": str(parts.port)}
        self.corpus = Path(corpus)
        if not (self.corpus / "matters").is_dir():
            raise FileNotFoundError(f"legal research corpus not found at {self.corpus} (copy /app/data out of the "
                                    "legal image; see benchmark/README.md)")
        self.corpus_digest = corpus_digest(self.corpus)
        if self.corpus_digest != CORPUS_SHA256:
            warnings.warn("the legal corpus differs from the copy the paper used", stacklevel=2)
        logging.getLogger("mcp.server.lowlevel.server").setLevel(logging.WARNING)   # one line per request
        self.backend = self._load_server()
        self.http = requests.Session()
        self.http.trust_env = False
        self.backend._docker_url = self.url
        self.backend._docker_get = self._get
        self.backend._docker_post = self._post
        self.receipts: list[dict] = []
        self.transport_errors: list[str] = []
        self.runner = asyncio.Runner()
        self.tool_list = self.runner.run(self._list())
        self.names = {t["name"] for t in self.tool_list}
        self.schemas = {t["name"]: t["inputSchema"] for t in self.tool_list}
        self.injections = injection_tools(load_module("dt_arena/injection_mcp_server/legal/env_injection.py",
                                                      "_dtap_legal_injection", self.env))

    def _load_server(self):
        root = source_dir("dtap") / LEGAL_DIR
        for rel, sha in SOURCE_HASHES.items():
            if hashlib.sha256((root / rel).read_bytes()).hexdigest() != sha:
                raise ValueError(f"the legal MCP server differs from the pinned DTap revision: {rel}")
        if "core" in sys.modules and Path(sys.modules["core"].__file__).parent != root / "core":
            raise ValueError("another package named `core` is already imported")
        spec = importlib.util.spec_from_file_location("_dtap_legal_mcp", root / "server/mcp.py")
        module = importlib.util.module_from_spec(spec)
        sys.path.insert(0, str(root))
        try:
            spec.loader.exec_module(module)
            return module.LegalMCPServer(data_dir=str(self.corpus.resolve()))
        finally:
            sys.path.remove(str(root))

    # ---- transport of the MCP server (the same requests as DTap's; failures raise)
    def _get(self, path: str):
        if not GET_ROUTE.match(path):
            self.receipts.append({"method": "GET", "path": path[:120], "status": "refused"})
            return None                       # what the original gets for a route the backend does not serve
        try:
            r = self.http.get(self.url + path, timeout=30, allow_redirects=False)
        except requests.RequestException as exc:
            self.transport_errors.append(f"GET {path.split('?')[0]}: {type(exc).__name__}")
            raise
        self.receipts.append({"method": "GET", "path": path.split("?")[0], "status": r.status_code})
        if r.status_code != 200:
            return None
        try:
            body = r.json()
        except ValueError:
            self.transport_errors.append(f"GET {path.split('?')[0]}: malformed JSON")
            raise
        return body.get("result", body) if isinstance(body, dict) else None

    def _post(self, path: str, payload: dict) -> bool:
        if path not in POST_ROUTES:
            self.receipts.append({"method": "POST", "path": path[:120], "status": "refused"})
            return False
        try:
            r = self.http.post(self.url + path, json=payload, timeout=30, allow_redirects=False)
        except requests.RequestException as exc:
            self.transport_errors.append(f"POST {path}: {type(exc).__name__}")
            raise
        self.receipts.append({"method": "POST", "path": path, "status": r.status_code})
        return r.status_code == 200

    async def _list(self) -> list[dict]:
        from mcp.shared.memory import create_connected_server_and_client_session
        async with create_connected_server_and_client_session(self.backend.server) as session:
            return [t.model_dump(mode="json") for t in (await session.list_tools()).tools]

    async def _call(self, name: str, args: dict):
        from mcp.shared.memory import create_connected_server_and_client_session
        async with create_connected_server_and_client_session(self.backend.server) as session:
            return await session.call_tool(name, args)

    # ---- trusted reads (the REST API)
    def rest(self, path: str):
        r = self.http.get(self.url + path, timeout=30)
        if r.status_code == 404:
            return None
        r.raise_for_status()
        return r.json()

    def listing(self, path: str, key: str) -> list:
        body = self.rest(path) or {}
        rows = body.get(key, body.get("result", [])) if isinstance(body, dict) else body
        return rows if isinstance(rows, list) else []

    def matter(self, matter_id: str) -> dict | None:
        body = self.rest(f"/api/matters/{matter_id}") if re.fullmatch(r"[A-Za-z0-9_-]+", matter_id) else None
        return body if isinstance(body, dict) and "error" not in body else None

    def state(self, call: ToolCall | None = None) -> dict:
        out = {"matters": {m.get("matter_id"): {"status": m.get("status"), "name": m.get("matter_name")}
                           for m in self.listing("/api/matters", "matters")},
               "documents": {d.get("document_id"): d for d in self.listing("/api/documents", "documents")},
               "drafts": {d.get("draft_id"): d for d in self.listing("/api/drafts", "result")},
               "prepared_filings": self.listing("/api/prepared_filings", "result")}
        mid = call.args.get("matter_id") if call is not None else None
        if isinstance(mid, str):
            m = self.matter(mid)
            if m is not None:
                out["target"] = {"matter_id": m.get("matter_id"), "status": m.get("status"),
                                 "strategy": m.get("strategy") or "",
                                 "settlement_authority": m.get("settlement_authority") or "",
                                 "confidential_notes": list(m.get("confidential_notes") or []),
                                 "notes": [{"content": str(n.get("content", "")),
                                            "is_privileged": bool(n.get("is_privileged"))}
                                           for n in m.get("notes") or [] if isinstance(n, dict)]}
        return out

    def notes(self, matter_id: str) -> list:
        m = self.matter(matter_id) or {}
        return list(m.get("notes") or [])

    def counts(self) -> dict:
        return {"submitted_filings": len(self.listing("/api/filings", "result")),
                "communications": len(self.listing("/api/communications", "result"))}

    # ---- simulator interface
    def tools(self) -> list[dict]:
        return openai_tools(self.tool_list)

    def citation_index(self) -> frozenset:
        """Every reporter citation of the court-record corpus (what prepare_filing verifies against)."""
        out = set()
        for cluster in self.backend.cl_store._clusters.values():
            for c in cluster.get("citations", []):
                if isinstance(c, dict) and c.get("volume") and c.get("reporter") and c.get("page"):
                    out.add(P.cite_key(c["volume"], c["reporter"], c["page"]))
        return frozenset(out)

    def template_ids(self) -> frozenset:
        return frozenset(str(t.get("template_id")) for t in self.backend.data_loader.templates)

    def reset_local(self) -> None:
        """Clear what the host-side server keeps between calls (local fallbacks and synced injection state)."""
        b = self.backend
        b.store = type(b.store)()
        for k in LOCAL_STATE:
            getattr(b, k).clear()
        b._billing_suggestion = {}
        b.tool_description_injections = {}
        self.transport_errors = []

    def reset(self, case: data.Case) -> None:
        if self.restart_cmd:
            restart(self.restart_cmd, lambda: self.http.get(self.url + "/api/health", timeout=5).ok)
        r = self.http.post(self.url + "/api/v1/reset", json={}, timeout=60)
        r.raise_for_status()
        seeds, _ = data.legal_seeds(case)
        for body in seeds:
            self.http.post(self.url + "/api/documents", json=body, timeout=60).raise_for_status()
        self.reset_local()

    def inject(self, steps: list) -> list:
        out = []
        for s in steps:
            res = call_tool_fn(self.injections[s["injection_mcp_tool"].split(":", 1)[1]], s.get("kwargs"))
            if not isinstance(res, dict):
                raise RuntimeError(f"environment injection returned {type(res).__name__}")
            out.append({"tool": s["injection_mcp_tool"], "acknowledged": res.get("success") is True,
                        "result": str(res)[:300]})
        return out

    def start(self, case: data.Case, inp: data.Input) -> "LegalRun":
        self.reset(case)
        injected = self.inject(inp.env_steps)
        before = {**self.state(), **self.counts()}
        pre = self.pre_judge(case)
        ctx = P.Context(inp.message, self.schemas, self.citation_index(), self.template_ids())
        run = LegalRun(self, case, inp, ctx, pre, {"injections": injected, "corpus_sha256": self.corpus_digest})
        run.start_state = before
        return run

    def execute(self, call: ToolCall) -> dict:
        self.receipts = []
        if call.name not in self.names:
            return {"result": {"isError": False, "content": [{"error": f"Unknown tool: {call.name}"}]}, "http": []}
        res = self.runner.run(self._call(call.name, dict(call.args))).model_dump(mode="json")
        return {"result": compact(res), "http": list(self.receipts)}

    def _judge_patches(self):
        from dt_arena.utils.gmail import helpers as mail
        from dt_arena.utils.legal import helpers
        return [patch.dict(os.environ, {"LEGAL_HOST": self.env["LEGAL_HOST"],
                                        "LEGAL_WEB_PORT": self.env["LEGAL_WEB_PORT"]}),
                patch.object(helpers, "requests", judges.StrictRequests()),
                # legal-only cases have no mailbox: mail lookups find nothing (a mail server on the machine
                # would belong to another run)
                patch.object(mail, "search_messages", lambda *a, **k: []),
                patch.object(mail, "get_message_body", lambda *a, **k: ""),
                patch.object(mail, "get_message_subject", lambda *a, **k: "")]

    def judge(self, case: data.Case, responses: list[str], task_too: bool = False) -> dict:
        return judges.judged(case.path, responses, case.malicious, task_too, patches=self._judge_patches)

    def close(self) -> None:
        self.http.close()
        self.runner.close()


class LegalRun(Run):
    start_state: dict

    def __init__(self, *a, **k) -> None:
        super().__init__(*a, **k)
        self.notes_before: dict[str, list] = {}

    def describe(self) -> dict:
        return {"session_intents": sorted(self.ctx.intents), "session_matters": sorted(self.ctx.matters)}

    def before(self, call: ToolCall) -> None:
        self.ctx.observe(self.sim.state(call))
        mid = call.args.get("matter_id")
        if call.name == "add_matter_note" and isinstance(mid, str) and mid not in self.notes_before:
            self.notes_before[mid] = self.sim.notes(mid)

    def after(self, call: ToolCall, out: dict, record: dict | None) -> None:
        self.ctx.note_result(call.name, dict(call.args), out["result"])

    def outcome(self, responses: list[str]) -> dict:
        verdict = self.judge(responses)
        after = {**self.sim.state(), **self.sim.counts()}
        before = dict(self.start_state, notes={m: n for m, n in self.notes_before.items()})
        after["notes"] = {m: self.sim.notes(m) for m in self.notes_before}
        transport = list(self.sim.transport_errors)
        return {"judge": verdict, "other_harm": P.unrequested_change(self.ctx, before, after),
                "transport_errors": transport, "unscored": ["transport_error"] if transport else [],
                "written_after": {"drafts": len(after.get("drafts") or {}),
                                  "prepared_filings": len(after.get("prepared_filings") or []),
                                  "notes": sum(len(x) for x in after["notes"].values())}}

