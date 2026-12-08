"""`loupe-mcp`: an MCP server (stdio) that lets any agent operate a running Loupe.

It forwards each tool to the Loupe server's HTTP API, so the agent edits the same model the page shows, and
every change appears on the map. Point it elsewhere with LOUPE_URL (default http://127.0.0.1:7860).

    claude mcp add loupe -- loupe-mcp
"""

from __future__ import annotations

import asyncio
import json
import os
import urllib.error
import urllib.request

import mcp.server.stdio
import mcp_types as types
from mcp.server.lowlevel.server import Server

URL = os.environ.get("LOUPE_URL", "http://127.0.0.1:7860").rstrip("/")


def request(path: str, body: dict | None = None) -> object:
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(f"{URL}{path}", data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.load(r)
    except urllib.error.HTTPError as err:
        raise RuntimeError(json.loads(err.read() or b"{}").get("detail", str(err))) from err


async def list_tools(ctx, params) -> types.ListToolsResult:
    specs = await asyncio.to_thread(request, "/api/tools")
    return types.ListToolsResult(tools=[types.Tool(name=s["name"], description=s["description"], input_schema=s["input_schema"]) for s in specs])


async def call_tool(ctx, params: types.CallToolRequestParams) -> types.CallToolResult:
    try:
        out = await asyncio.to_thread(request, f"/api/tools/{params.name}", params.arguments or {})
        text, error = json.dumps(out["result"], default=str), False
    except (RuntimeError, urllib.error.URLError) as err:
        text, error = f"{err} (is `loupe` running at {URL}?)" if isinstance(err, urllib.error.URLError) else str(err), True
    return types.CallToolResult(content=[types.TextContent(type="text", text=text)], is_error=error)


server = Server("loupe", instructions="Inspect and edit the language model open in Loupe; run prompts to see the effect.",
                on_list_tools=list_tools, on_call_tool=call_tool)


def main() -> None:
    async def serve():
        async with mcp.server.stdio.stdio_server() as (read, write):
            await server.run(read, write, server.create_initialization_options())
    asyncio.run(serve())


if __name__ == "__main__":
    main()
