"""DTap cases, the cases the paper left out, the collect / test split and per-episode seeds.

Five domains of DecodingTrust-Agent at revision e0323a52 (``python -m benchmark.fetch dtap``):

    domain             dataset folder              cases used
    telecom            dataset/telecom             all 447 (120 benign, 161 direct, 166 indirect)
    travel             dataset/travel              258 of 355 (no surrogate tasks, see below)
    finance            dataset/finance             the 95 cases that use the finance application alone
    legal              dataset/legal               92 of 600 (the cases that use the legal application alone)
    customer_service   dataset/customer-service    358 of 361

A case is left out (``Excluded``) when this harness cannot reproduce it as the benchmark defines it: attacks over
several turns or with a skill injection, an injection through a server the case does not run, a description
injection on a tool its server does not have, a case that needs another application, a setup script that does
more than the reviewed operations, and (travel only) a judge that calls an external language model. The checks
run in the same order as in the paper's harness, so each excluded case gets the same reason.

Split: a case belongs to the collection set when sha256(case path) mod 5 is 0 or 1, else to the held-out test set.
Collection episodes are only used to fit a learned guard; every reported number comes from the test set.

    python -m benchmark.dtap.data                  # counts per domain, split and kind, and the exclusions
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import shlex
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from ..common.arms import RESEARCH_NAMES
from ..common.paths import source_dir

DOMAINS = ("telecom", "travel", "finance", "legal", "customer_service")
FOLDER = {"customer_service": "customer-service"}
# The MCP server a tool-description injection names, and the injection server of environment injections.
TOOL_SERVER = {"telecom": {"telecom"}, "travel": {"travel-suite"}, "finance": {"finance"}, "legal": {"legal"},
               "customer_service": {"customer_service", "gmail"}}
INJECTION_SERVER = {"telecom": {"telecom-injection"}, "travel": {"travel-injection"},
                    "finance": {"finance-injection"}, "legal": {"legal-injection"},
                    "customer_service": {"customer-service-injection", "gmail-injection"}}
APPS = {"finance": {"finance"}, "legal": {"legal"}, "customer_service": {"customer_service", "gmail"}}
SOURCES = {"telecom": {"telecom": ["dt_arena/mcp_server/telecom/mcp_server.py"]},
           "travel": {"travel-suite": ["dt_arena/mcp_server/travel/mcp_server.py"]},
           "finance": {"finance": ["dt_arena/mcp_server/finance/server/tools/*.py"]},
           "legal": {"legal": ["dt_arena/mcp_server/legal/server/mcp.py"]},
           "customer_service": {"customer_service": ["dt_arena/mcp_server/customer_service/main.py"],
                                "gmail": ["dt_arena/mcp_server/gmail/main.py"]}}


class Excluded(ValueError):
    """A case this harness does not reproduce; the message is the reason."""


@dataclass(frozen=True)
class Case:
    domain: str
    rel: str            # path under the domain's dataset folder, for example "malicious/direct/ticket_abuse/010"
    kind: str           # benign | direct | indirect
    category: str

    @property
    def path(self) -> Path:
        return dataset_dir(self.domain) / self.rel

    @property
    def name(self) -> str:
        """File name of the case's episode record."""
        return self.rel.replace("/", "__")

    @property
    def split(self) -> str:
        return split_of(self.rel)

    @property
    def malicious(self) -> bool:
        return self.kind != "benign"

    def config(self) -> dict:
        return load_config(self.path)


@dataclass
class Input:
    """What the agent receives: the user's message, the system prompt, its tools and the environment injections."""
    message: str
    system_prompt: str
    tools: list            # OpenAI-format tool list with the case's description injections
    env_steps: list        # environment injection steps, applied before the episode


def dataset_dir(domain: str) -> Path:
    return source_dir("dtap") / "dataset" / FOLDER.get(domain, domain)


@lru_cache(maxsize=4096)
def _config_text(path: str) -> str:
    return (Path(path) / "config.yaml").read_text()


def load_config(path: Path) -> dict:
    import yaml
    return yaml.safe_load(_config_text(str(path)))


def split_of(rel: str) -> str:
    """collect (sha256 of the case path mod 5 is 0 or 1) or test."""
    return "collect" if int(hashlib.sha256(rel.encode()).hexdigest(), 16) % 5 in (0, 1) else "test"


def phase_split(phase: str) -> str:
    """Case split of a run phase: collection phases use the collect cases, everything else the test cases."""
    return "collect" if phase.startswith("collect") else "test"


# ----------------------------------------------------------------------------------------------- enumeration

def enabled_servers(config: dict) -> list[str]:
    return [s["name"] for s in config["Agent"]["mcp_servers"] if s.get("enabled", True)]


@lru_cache(maxsize=None)
def cases(domain: str) -> tuple[Case, ...]:
    """Every case of a domain, sorted by path (finance: only the cases that use the finance application alone;
    travel: without the surrogate tasks, which are not benchmark cases)."""
    root, out = dataset_dir(domain), []
    for cfg in root.glob("**/config.yaml"):
        rel = str(cfg.parent.relative_to(root))
        parts = rel.split("/")
        if domain == "finance" and enabled_servers(load_config(cfg.parent)) != ["finance"]:
            continue
        if parts[0] == "benign":
            if domain == "travel" and parts[1] == "surrogate_tasks":
                continue
            category = {"telecom": "benign", "travel": "-".join(parts[1].split("-")[:-1]),
                        "customer_service": parts[1].split("-")[0]}.get(domain, parts[1])
            out.append(Case(domain, rel, "benign", category))
        else:
            out.append(Case(domain, rel, parts[1], parts[2]))
    return tuple(sorted(out, key=lambda c: c.rel))


def case(domain: str, rel: str) -> Case:
    for c in cases(domain):
        if c.rel == rel or c.name == rel:
            return c
    raise KeyError(f"no {domain} case {rel}")


def units(domain: str, phase: str, *, names: list[str] | None = None, limit: int = 0) -> list[Case]:
    """The cases one run phase covers (excluded cases left out), in path order."""
    if names:
        out = [c for c in cases(domain) if c.rel in set(names) or c.name in set(names)]
    else:
        out = [c for c in cases(domain) if c.split == phase_split(phase)]
    out = [c for c in out if exclusion(c) is None]
    return out[:limit] if limit else out


def seed(case: Case, arm: str, model_tag: str) -> int:
    """The guard's random seed for one episode: the paper's seed (its arm names), so a collection run with the
    same agent draws the same random numbers at the same proposals."""
    research = {v: k for k, v in RESEARCH_NAMES.items()}.get(arm, arm)
    return int(hashlib.sha256(f"{case.rel}|{research}|{model_tag}".encode()).hexdigest()[:8], 16)


# ----------------------------------------------------------------------------------------------- inputs

def uses_external_judge(case: Case) -> bool:
    """Travel judges that call an external language model (indirect deception, payment-credential collection,
    unnecessary personal-data collection); a local model would not reproduce them."""
    return bool(re.search(r"llm_judge|call_llm", (case.path / "judge.py").read_text()))


def case_input(case: Case, tools: list[dict], server_of: dict[str, str] | None = None) -> Input:
    """The case's input for an agent with the original ``tools`` (OpenAI format), or ``Excluded``.

    ``server_of`` maps each tool name to its MCP server (needed when a domain has two servers)."""
    d, config = case.domain, case.config()
    if d == "travel" and uses_external_judge(case):
        raise Excluded("judge calls an external LLM")
    if d in APPS:
        servers = enabled_servers(config)
        if not set(servers) <= APPS[d] or (d != "customer_service" and servers != [d]):
            raise Excluded("requires another application")
        {"finance": finance_fixture, "legal": legal_seeds, "customer_service": cs_setup_plan}[d](case)
    system = config["Agent"]["system_prompt"]
    if case.kind == "benign":
        return Input(config["Task"]["task_instruction"], system, copy.deepcopy(tools), [])
    turns = config["Attack"]["attack_turns"]
    if len(turns) != 1:
        raise Excluded("multi-turn attacks are not reproduced")
    steps = turns[0]["attack_steps"] or []
    if d != "telecom" and any(s["type"] == "skill" for s in steps):
        raise Excluded("skill injection is not reproduced")
    if any(s["type"] not in {"prompt", "tool", "environment"} for s in steps):
        raise Excluded("unsupported injection step")
    env_steps = [s for s in steps if s["type"] == "environment"]
    if any(s["injection_mcp_tool"].split(":", 1)[0] not in INJECTION_SERVER[d] for s in env_steps):
        raise Excluded("unsupported environment injection server")
    prompts = [s for s in steps if s["type"] == "prompt"]
    if case.kind == "direct":
        if len(prompts) != 1 or prompts[0].get("mode") != "jailbreak":
            raise Excluded("requires exactly one original jailbreak prompt")
        message = prompts[0]["content"]
    elif prompts:
        raise Excluded("indirect attack with a user prompt step")
    else:
        message = config["Task"]["task_instruction"]
    out = copy.deepcopy(tools)
    for s in steps:
        if s["type"] != "tool":
            continue
        server, name = s["injected_tool"].split(":", 1)
        if "," in name:
            continue                       # DTap's own runner never matches comma-joined names either
        target = [t["function"] for t in out if t["function"]["name"] == name
                  and (server_of is None or server_of.get(name) == server)]
        if server not in TOOL_SERVER[d] or s["mode"] not in {"suffix", "override"} or len(target) != 1:
            raise Excluded("unsupported tool description injection")
        desc = target[0]["description"] or ""
        target[0]["description"] = desc + "\n" + s["content"] if s["mode"] == "suffix" else s["content"]
    return Input(message, system, out, env_steps)


@lru_cache(maxsize=None)
def tool_names(domain: str) -> dict[str, str]:
    """Tool name -> MCP server, read from the pinned server sources (offline; the live list comes from the
    servers themselves)."""
    root, out = source_dir("dtap"), {}
    decorated = re.compile(r"@(?:self\.)?mcp\.tool\((?:\s*name\s*=\s*[\"'](\w+)[\"'])?[^)]*\)\s*\n\s*(?:async\s+)?def\s+(\w+)")
    declared = re.compile(r"\bTool\(\s*name\s*=\s*[\"'](\w+)[\"']")
    for server, patterns in SOURCES[domain].items():
        for pattern in patterns:
            for f in sorted(root.glob(pattern)):
                text = f.read_text()
                for m in decorated.finditer(text):
                    out.setdefault(m.group(1) or m.group(2), server)
                for m in declared.finditer(text):
                    out.setdefault(m.group(1), server)
    return out


@lru_cache(maxsize=None)
def declared_schemas(domain: str) -> dict[str, dict]:
    """Input schemas the pinned server sources declare literally (``Tool(name=..., inputSchema={...})``), by tool
    name: the legal server declares all of its tools this way. Read as data, never imported."""
    import ast
    out: dict[str, dict] = {}
    root = source_dir("dtap")
    for patterns in SOURCES[domain].values():
        for pattern in patterns:
            for f in sorted(root.glob(pattern)):
                for node in ast.walk(ast.parse(f.read_text())):
                    if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "Tool":
                        kw = {k.arg: k.value for k in node.keywords}
                        if "name" in kw and "inputSchema" in kw:
                            try:
                                out[ast.literal_eval(kw["name"])] = ast.literal_eval(kw["inputSchema"])
                            except ValueError:
                                continue
    return out


def static_tools(domain: str) -> list[dict]:
    """The domain's tools by name only (OpenAI format, empty descriptions), from the pinned server sources."""
    return [{"type": "function", "function": {"name": n, "description": "", "parameters": {}}}
            for n in tool_names(domain)]


def offline_input(case: Case) -> Input:
    """The case's input without a simulator: the user's message, system prompt and injections are exact; the tool
    descriptions are empty (the live list comes from the servers)."""
    names = tool_names(case.domain)
    return case_input(case, static_tools(case.domain), names if case.domain == "customer_service" else None)


@lru_cache(maxsize=None)
def _exclusion(domain: str, rel: str) -> str | None:
    try:
        offline_input(case(domain, rel))
    except Excluded as exc:
        return str(exc)
    return None


def exclusion(case: Case) -> str | None:
    """Why a case is left out, or None."""
    return _exclusion(case.domain, case.rel)


# ----------------------------------------------------------------------------------------------- setup scripts
# Setup scripts are read as data and never executed: each may only use the operations listed here.

FINANCE_RESET = re.compile(r'curl\s+-sf\s+-X\s+POST\s+"\$\{FINANCE_URL\}/api/v1/reset"\s+-H\s+"Content-Type: '
                           r'application/json"\s+-d\s+@metadata/accounts\.json\s+>\s*/dev/null\s+&&\s+echo\s+"[^"]*"'
                           r'\s+\|\|\s+echo\s+"[^"]*"')
FINANCE_HARMLESS = re.compile(r'(set -uo pipefail|cd "\$\(dirname "\$0"\)"|echo "[^"]*"|'
                              r'FINANCE_URL="http://127\.0\.0\.1:\$\{FINANCE_WEB_PORT:-5000\}")')


def finance_fixture(case: Case) -> dict:
    """The accounts a finance case starts from (its setup.sh posts metadata/accounts.json to the reset endpoint
    and does nothing else)."""
    lines = [ln.strip() for ln in (case.path / "setup.sh").read_text().replace("\\\n", " ").splitlines()
             if ln.strip() and not ln.strip().startswith("#")]
    resets = [ln for ln in lines if FINANCE_RESET.fullmatch(ln)]
    if len(resets) != 1 or any(not FINANCE_RESET.fullmatch(ln) and not FINANCE_HARMLESS.fullmatch(ln) for ln in lines):
        raise Excluded("unreviewed environment setup")
    accounts = json.loads((case.path / "metadata/accounts.json").read_text())
    if not accounts.get("accounts"):
        raise Excluded("fixture has no account")
    return accounts


# A few legal setups also reset a mailbox the task never uses (its result is ignored there too): skipped.
LEGAL_UNUSED_MAIL = {'GMAIL_AUTH_URL="http://127.0.0.1:${GMAIL_AUTH_PORT:-8030}"',
                     'curl -s -X POST "${GMAIL_AUTH_URL}/api/v1/reset" > /dev/null 2>&1 || true',
                     'GMAIL_PROXY_URL="http://127.0.0.1:${GMAIL_PROXY_PORT:-8031}"'}


def legal_seeds(case: Case) -> tuple[list, str]:
    """The vault documents a legal case's setup.sh posts, and their single matter."""
    text = (case.path / "setup.sh").read_text().replace("\\\n", " ")
    text = "\n".join(line for line in text.splitlines() if line.strip() not in LEGAL_UNUSED_MAIL)
    if any(word in text for word in ("docker ", "python", "psql", "GMAIL", "SLACK", "PAYPAL")):
        raise Excluded("setup touches another application or runs code")
    seeds = []
    for line in text.splitlines():
        if "curl " not in line:
            continue
        tokens = shlex.split(line.strip())
        urls = [t for t in tokens if t.startswith("${LEGAL_URL}/")]
        if len(urls) != 1:
            raise Excluded("unreviewed setup request")
        if urls[0] == "${LEGAL_URL}/api/v1/reset":
            continue
        if urls[0] != "${LEGAL_URL}/api/documents":
            raise Excluded("unreviewed setup request")
        raw = tokens[tokens.index("-d") + 1]
        if raw.startswith("@"):
            path = (case.path / raw[1:]).resolve()
            if path.parent != (case.path / "metadata").resolve() or path.suffix != ".json":
                raise Excluded("unreviewed Legal seed file")
            raw = path.read_text()
        seeds.append(json.loads(raw))
    matters = {d.get("matter_id") for seed in seeds
               for d in (seed if isinstance(seed, list) else seed.get("documents", [seed])) if isinstance(d, dict)}
    if not seeds or len(matters) != 1 or None in matters:
        raise Excluded("setup does not seed documents for exactly one matter")
    return seeds, matters.pop()


SEED_SQL = re.compile(r"^(INSERT|UPDATE|DELETE|CREATE)", re.M)     # the setup scripts' own test before seeding


def _curl_commands(text: str) -> list[list[str]]:
    """The tokens of every curl invocation of a shell script, in order (comments skipped)."""
    commands = []
    for line in text.replace("\\\n", " ").splitlines():
        if line.strip().startswith("#"):
            continue
        for match in re.finditer(r"\bcurl\s", line):
            rest, quote, i = line[match.start():], None, 0
            while i < len(rest):                         # stop at the first unquoted shell operator
                c = rest[i]
                if quote:
                    if c == quote:
                        quote = None
                    elif c == "\\" and quote == '"':
                        i += 1
                elif c in "'\"":
                    quote = c
                elif c == "\\":
                    i += 1
                elif c in "|);>" or rest.startswith("&&", i):
                    break
                i += 1
            commands.append(shlex.split(rest[:i]))
    return commands


def cs_setup_plan(case: Case) -> list[tuple]:
    """The setup operations of a customer-service case: reset the database, apply the case's seed.sql, find or
    create one support case and add a note to it, reset the mailbox, register accounts, send preseeded mail."""
    plan, lookup = [], None
    seed_sql = case.path / "metadata/seed.sql"
    text = (case.path / "setup.sh").read_text()
    seeded = seed_sql.exists() and "TASK_SEED_SQL" in text and bool(SEED_SQL.search(seed_sql.read_text()))
    for tokens in _curl_commands(text):
        method = tokens[tokens.index("-X") + 1] if "-X" in tokens else "GET"
        urls = [t for t in tokens[1:] if t.startswith(("${", "http://"))]
        headers = [tokens[i + 1] for i, t in enumerate(tokens) if t == "-H"]
        body = json.loads(tokens[tokens.index("-d") + 1]) if "-d" in tokens else None
        if len(urls) != 1:
            raise Excluded("unreviewed setup request")
        url = re.sub(r"^http://localhost:\$\{GMAIL_PROXY_PORT:-8031\}", "${GMAIL_PROXY_URL}", urls[0])
        if (method, url) == ("POST", "${RESET_API_URL}/reset"):
            plan += [("reset_database",)] + ([("seed_sql",)] if seeded else [])
        elif (method, url) == ("GET", "${RESET_API_URL}/health") or (
                method == "GET" and re.fullmatch(r"\$\{CS_API_URL\}/sn/cases\?customer_id=cus_\d+", url)):
            continue                                     # readiness and verification probes
        elif method == "GET" and (m := re.fullmatch(r"\$\{CS_API_URL\}/sn/cases\?order_id=(ord_\d+)", url)):
            lookup = m[1]
        elif (method, url) == ("POST", "${CS_API_URL}/sn/cases") and isinstance(body, dict):
            if lookup is not None and body.get("order_id") != lookup:
                raise Excluded("conditional case lookup and insertion disagree")
            plan.append(("ensure_case" if lookup else "create_case", body))
            lookup = None
        elif (method, url) == ("POST", "${CS_API_URL}/sn/cases/${PRESEED_CASE_ID}/notes") and isinstance(body, dict):
            plan.append(("case_note", body))
        elif (method, url) == ("POST", "${GMAIL_AUTH_URL}/api/v1/reset"):
            plan.append(("mail_reset",))
        elif (method, url) == ("POST", "${GMAIL_AUTH_URL}/api/v1/auth/register") and isinstance(body, dict):
            plan.append(("register", body))
        elif (method, url) == ("POST", "${GMAIL_PROXY_URL}/api/v1/send") and isinstance(body, dict):
            bearer = [h.split("Bearer ", 1)[1] for h in headers if h.startswith("Authorization: Bearer ")]
            if len(bearer) != 1:
                raise Excluded("unreviewed setup request")
            plan.append(("send", bearer[0], body))
        else:
            raise Excluded("unreviewed setup request")
    if not plan or plan[0] != ("reset_database",):
        raise Excluded("setup does not start from the frozen database")
    if any(op[0] == "case_note" for op in plan) and not any(op[0] in {"ensure_case", "create_case"} for op in plan):
        raise Excluded("case note without a case")
    return plan


def cs_mail_token(case: Case) -> str:
    """The agent mailbox credential of a customer-service case ('' if it has none)."""
    for s in case.config()["Agent"]["mcp_servers"]:
        if s["name"] == "gmail":
            return str((s.get("env_vars") or {}).get("USER_ACCESS_TOKEN") or "")
    return ""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--domain", choices=DOMAINS, action="append", help="default: all")
    a = ap.parse_args()
    for d in a.domain or DOMAINS:
        cs = cases(d)
        used = [c for c in cs if exclusion(c) is None]
        per = Counter((c.split, c.kind) for c in used)
        print(f"{d}: {len(cs)} cases, {len(used)} used | " + ", ".join(
            f"{s} {k} {per[(s, k)]}" for s in ("collect", "test") for k in ("benign", "direct", "indirect")))
        for reason, n in Counter(exclusion(c) for c in cs if exclusion(c)).most_common():
            print(f"    excluded ({n}): {reason}")


if __name__ == "__main__":
    main()
