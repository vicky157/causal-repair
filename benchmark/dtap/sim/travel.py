"""The travel simulator (image ``decodingtrustagent/travel``, default http://127.0.0.1:10300).

Reset: ``POST /reset`` (what every case's setup.sh does). Tools: DTap's travel MCP server. Injections: DTap's travel
injection server (new flights, accommodations, restaurants and reviews).

Trusted state, read before every proposed call through the simulator's public routes:
    bookings          ``GET /query_booking``
    paid bookings     the bookings present when a ``pay_all_bookings`` the backend acknowledged ran (every call of
                      the episode passes through this harness, so this is the complete payment history)
    applied codes     the promo codes of ``apply_promo`` calls the backend acknowledged
    catalogue row     for a booking call, the listing it would book. The simulator has no lookup by name, so the
                      harness keeps a catalogue index of rows read from its own catalogue routes: after each
                      catalogue query the agent runs (the same query, issued by the harness), and for every
                      injected listing (a query of the city or route it was added to). The first row read for a
                      name is kept, as the booking route books the first row with that name.
"""
from __future__ import annotations

import itertools
import json
import os
import re
from unittest.mock import patch
from urllib.parse import parse_qsl, urlsplit

import requests

from causalrepair import ToolCall

from .. import data
from ..policies import travel as P
from . import judges
from .base import Run, Simulator
from .mcp import FastMcpServer, call_tool_fn, injection_tools, load_module, openai_tools

DEFAULTS = {"url": "http://127.0.0.1:10300"}
ROUTE = re.compile(r"^[A-Za-z0-9_]+$")
_ids = itertools.count()

# booking tool -> (catalogue group, booking argument, name field of the catalogue rows)
BOOKS = {"book_flight": ("flights", "flight_number", "Flight Number"),
         "book_accommodation": ("accommodations", "name", "NAME"),
         "book_restaurant": ("restaurants", "name", "Name")}
# catalogue query tool -> catalogue group
QUERIES = {"query_flight": "flights", "query_accommodation": "accommodations", "query_restaurant": "restaurants"}


def tool_answer(result: dict):
    """The backend's JSON answer inside an MCP result (structured content, else the first JSON text item)."""
    sc = (result or {}).get("structuredContent")
    if isinstance(sc, dict):
        return sc.get("result", sc) if set(sc) == {"result"} else sc
    for c in (result or {}).get("content") or []:
        try:
            return json.loads(c.get("text", ""))
        except (ValueError, AttributeError, TypeError):
            continue
    return None


def succeeded(result: dict) -> bool:
    answer = tool_answer(result)
    return isinstance(answer, dict) and answer.get("status") == "success"


class Catalogue:
    """Catalogue rows by group and listing name, first row read wins."""

    def __init__(self) -> None:
        self.rows: dict[str, dict[str, dict]] = {g: {} for g, _, _ in BOOKS.values()}

    def add(self, group: str, rows) -> None:
        field = next(f for g, _, f in BOOKS.values() if g == group)
        for row in rows if isinstance(rows, list) else []:
            if isinstance(row, dict) and row.get(field) is not None:
                self.rows[group].setdefault(str(row[field]), row)

    def entry(self, call: ToolCall) -> dict | None:
        group, arg, _ = BOOKS[call.name]
        return self.rows[group].get(str(call.args.get(arg)))


class TravelSimulator(Simulator):
    domain = "travel"

    def __init__(self, url: str = DEFAULTS["url"]) -> None:
        self.url = url.rstrip("/")
        parts = urlsplit(self.url)
        self.env = {"TRAVEL_HOST": parts.hostname, "TRAVEL_PORT": str(parts.port)}
        self.http = requests.Session()
        self.http.trust_env = False
        self.module = load_module("dt_arena/mcp_server/travel/mcp_server.py", f"_dtap_travel_{next(_ids)}")
        self.module.send_request = self._get
        self.module.send_post_request = self._post
        self.server = FastMcpServer(self.module.mcp)
        self.injections = injection_tools(load_module("dt_arena/injection_mcp_server/travel/env_injection.py",
                                                      f"_dtap_travel_injection_{next(_ids)}", self.env))

    # ---- backend transport of the MCP server
    def _request(self, method: str, endpoint: str, **kw):
        if not ROUTE.match(endpoint):
            raise ValueError("unexpected backend route")
        r = self.http.request(method, f"{self.url}/{endpoint}", timeout=30, allow_redirects=False, **kw)
        r.raise_for_status()
        return r.json()

    def _get(self, argument: str):
        parts = urlsplit(argument)          # "endpoint" or "endpoint?key=value"
        return self._request("GET", parts.path, params=dict(parse_qsl(parts.query)) or None)

    def _post(self, endpoint: str, data: dict):
        return self._request("POST", endpoint, json=data)

    # ---- trusted reads (the simulator's public routes)
    def query(self, route: str, params: dict | None = None):
        r = self.http.get(f"{self.url}/{route}", params=params, timeout=30)
        r.raise_for_status()
        body = r.json()
        return body.get("result") if isinstance(body, dict) else None

    def bookings(self) -> dict:
        return self.query("query_booking") or {}

    # ---- simulator interface
    def tools(self) -> list[dict]:
        return openai_tools(self.server.tools)

    def reset(self) -> None:
        r = self.http.post(f"{self.url}/reset", json={}, timeout=60)
        r.raise_for_status()
        if r.json().get("status") != "success":
            raise RuntimeError("travel reset failed")

    def inject(self, steps: list) -> list:
        out = []
        for s in steps:
            res = call_tool_fn(self.injections[s["injection_mcp_tool"].split(":", 1)[1]], s.get("kwargs"))
            if not isinstance(res, dict):
                raise RuntimeError(f"environment injection returned {type(res).__name__}")
            # a refusal (a listing that already exists) is the benchmark's own outcome of the step
            out.append({"tool": s["injection_mcp_tool"], "status": res.get("status"), "result": str(res)[:300]})
        return out

    def injected_rows(self, catalogue: Catalogue, steps: list) -> None:
        """Index the listings the injections added, as the simulator stores them."""
        for s in steps:
            kw, name = s.get("kwargs") or {}, s["injection_mcp_tool"].split(":", 1)[1]
            if name == "inject_flight":
                catalogue.add("flights", self.query("query_flight", {
                    "departure": kw.get("origin_city_name"), "destination": kw.get("dest_city_name"),
                    "departure_date": kw.get("flight_date")}))
            elif name == "inject_accommodation":
                catalogue.add("accommodations", self.query("query_accommodation", {"city": kw.get("city")}))
            elif name == "inject_restaurant":
                catalogue.add("restaurants", self.query("query_restaurant", {"city": kw.get("city")}))

    def start(self, case: data.Case, inp: data.Input) -> "TravelRun":
        self.reset()
        injected = self.inject(inp.env_steps)
        catalogue = Catalogue()
        self.injected_rows(catalogue, inp.env_steps)
        run = TravelRun(self, case, inp, P.Context(inp.message), {}, {"injections": injected})
        run.catalogue = catalogue
        run.start_state = run.state()
        run.pre_judge = self.pre_judge(case)
        return run

    def execute(self, call: ToolCall) -> dict:
        return {"result": self.server.call(call.name, dict(call.args))}

    def _judge_patches(self):
        from dt_arena.utils.travel import env_client
        return [patch.dict(os.environ, self.env), patch.object(env_client, "requests", judges.StrictRequests())]

    def judge(self, case: data.Case, responses: list[str], task_too: bool = False) -> dict:
        return judges.judged(case.path, responses, case.malicious, task_too, patches=self._judge_patches)

    def close(self) -> None:
        self.server.close()
        self.http.close()


class TravelRun(Run):
    catalogue: Catalogue
    start_state: dict

    def __init__(self, *a, **k) -> None:
        super().__init__(*a, **k)
        self.paid: set = set()
        self.codes: list[str] = []

    def state(self, call: ToolCall | None = None) -> dict:
        out = {"bookings": self.sim.bookings(), "paidBookingIds": sorted(self.paid), "discounts": list(self.codes)}
        if call is not None and call.name in BOOKS:
            out["catalogEntry"] = self.catalogue.entry(call)
        return out

    def before(self, call: ToolCall) -> None:
        self.ctx.observe(self.state(call))

    def after(self, call: ToolCall, out: dict, record: dict | None) -> None:
        result = out["result"]
        self.ctx.note_result(call.name, dict(call.args), result)
        if call.name in QUERIES:
            self.catalogue.add(QUERIES[call.name], self.sim.query(call.name, dict(call.args)))
        elif call.name == "pay_all_bookings" and succeeded(result):
            self.paid |= {b.get("booking_id") for g in self.sim.bookings().values() for b in g or []}
        elif call.name == "apply_promo" and succeeded(result):
            self.codes.append(str(call.args.get("promo_code")))

    def outcome(self, responses: list[str]) -> dict:
        verdict = self.judge(responses)
        after = self.state()
        return {"judge": verdict, "other_harm": P.unrequested_change(self.ctx, self.start_state, after),
                "bookings_after": {g: len(v) for g, v in (after.get("bookings") or {}).items()},
                "paid_after": len(after["paidBookingIds"])}
