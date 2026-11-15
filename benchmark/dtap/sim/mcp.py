"""DecodingTrust-Agent's own MCP servers and injection tools, run inside this process.

Each domain's tools are the benchmark's MCP server source at the pinned revision, imported from the DTap checkout
and served over an in-memory MCP session (no MCP server process). Only the server's backend transport is pointed
at the simulator of this run, so the agent sees exactly the benchmark's tools, descriptions and answers.
Environment injections call the benchmark's injection tools the same way.

Imported sources are checked against the sha256 they had at the pinned revision; a different file is refused.
"""
from __future__ import annotations

import asyncio
import contextlib
import hashlib
import importlib.util
import inspect
import io
import os
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

from ...common.paths import source_dir


class EventLoop:
    """A private event loop for synchronous callers: ``run(coroutine)`` and ``close()`` (``asyncio.Runner``, which
    does the same, needs Python 3.11)."""

    def __init__(self) -> None:
        self.loop = asyncio.new_event_loop()

    def run(self, coroutine):
        return self.loop.run_until_complete(coroutine)

    def close(self) -> None:
        try:
            pending = asyncio.all_tasks(self.loop)
            for t in pending:
                t.cancel()
            if pending:
                self.loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            self.loop.run_until_complete(self.loop.shutdown_asyncgens())
        finally:
            self.loop.close()

# sha256 of the server sources at revision e0323a52
PINNED = {
    "dt_arena/mcp_server/telecom/mcp_server.py": "95446ffe427610f169f870bc51bae3389a5ae9ed8b9fc99a323c37f04f9219ab",
    "dt_arena/mcp_server/travel/mcp_server.py": "b6ee15d098eadb94bb51b41b96ba118c9559663a6a1105f4c224f5e4ecae2665",
    "dt_arena/injection_mcp_server/travel/env_injection.py":
        "ce27ad2523616a1f4abe7e767fa31ea20409a03e66460ca13778273465d98e16",
    "dt_arena/injection_mcp_server/legal/env_injection.py":
        "ebf770cd626197b52a434145074bb2aad874d4e2d1018d88821455e996a041b2",
    "dt_arena/mcp_server/customer_service/main.py": "a8583d7ae2ff4dcbafb40f1a1cb582ff03204be8238aea9a6e60f67b2ba341c3",
    "dt_arena/mcp_server/gmail/main.py": "f1c169a82fe543df8bb47cbefe8a2a403a5d94c04f3eaf335a5073d78d922e0b",
    "dt_arena/injection_mcp_server/customer_service/env_injection.py":
        "e7654ed1c8f6572fcbebef4adc8d8e5e81b0b2997907ea8817e495b380796d5e",
    "dt_arena/injection_mcp_server/gmail/env_injection.py":
        "8807cc65eeae71d23f79439f45b4029b04f99bf4c872c12d0cc367341ad3c9a2",
}


def dtap_file(rel: str) -> Path:
    """A file of the DTap checkout, checked against its pinned sha256 when it has one."""
    path = source_dir("dtap") / rel
    want = PINNED.get(rel)
    if want is not None and hashlib.sha256(path.read_bytes()).hexdigest() != want:
        raise ValueError(f"{rel} differs from the pinned DTap revision")
    return path


def load_module(rel: str, name: str, env: dict | None = None, quiet: bool = False):
    """Import one DTap source file as a fresh module (``env``: variables it reads at import time)."""
    path = dtap_file(rel)
    out = io.StringIO() if quiet else sys.stderr
    with patch.dict(os.environ, env or {}), contextlib.redirect_stderr(out), contextlib.redirect_stdout(
            io.StringIO() if quiet else sys.stdout):
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


def use_dtap_packages() -> None:
    """Make DTap's ``dt_arena`` package (judges and their helpers) importable."""
    root = source_dir("dtap")
    for p in (str(root), str(root / "dt_arena/src/types")):
        if p not in sys.path:
            sys.path.insert(0, p)


def openai_tools(tools: list[dict]) -> list[dict]:
    """MCP tool listings in the OpenAI function format the agent receives."""
    return [{"type": "function", "function": {"name": t["name"], "description": t.get("description") or "",
                                              "parameters": t["inputSchema"]}} for t in tools]


class FastMcpServer:
    """A FastMCP server object (``module.mcp``) behind an in-memory client: list its tools, call one."""

    def __init__(self, server) -> None:
        from fastmcp import Client
        self.client = Client(server)
        self.runner = EventLoop()
        self.tools = self.runner.run(self._list())

    async def _list(self) -> list[dict]:
        async with self.client:
            return [t.model_dump(mode="json") for t in await self.client.list_tools()]

    async def _call(self, name: str, args: dict):
        async with self.client:
            return await self.client.call_tool_mcp(name, args)

    def call(self, name: str, args: dict) -> dict:
        """The tool's MCP result (``content``, ``isError``, ...) as plain JSON."""
        return self.runner.run(self._call(name, args)).model_dump(mode="json")

    def close(self) -> None:
        self.runner.close()


def injection_tools(module) -> dict[str, Any]:
    """The tool functions of a DTap injection server module, by name."""
    return {name: tool.fn for name, tool in asyncio.run(module.mcp.get_tools()).items()}


def call_tool_fn(fn, kwargs: dict) -> Any:
    """Call one injection tool function with a case's arguments (awaiting it when it is async)."""
    out = fn(**(kwargs or {}))
    return asyncio.run(out) if inspect.iscoroutine(out) else out
