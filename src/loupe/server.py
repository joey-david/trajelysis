"""The HTTP API behind the viewer, and the built front end.

Read-only map data (structure, tiles, values) has its own endpoints; everything that acts on the model goes
through the tool registry at /api/tools/<name>, which the page, the chat and the MCP server share.
"""

from __future__ import annotations

import base64
import threading
from pathlib import Path

import numpy as np
from fastapi import Body, FastAPI, HTTPException, Response
from fastapi.staticfiles import StaticFiles

from loupe.chat import Chat
from loupe.session import Session
from loupe.tools import TOOLS, Context, call

STATIC = Path(__file__).parent / "static"


def create_app(ref: str, revision: str | None = None, cache: Path | None = None, device: str | None = None) -> FastAPI:
    lock = threading.Lock()
    chat = Chat()

    def open_model(name: str) -> Session:
        """Open another model in place of the current one; its edits and the chat are dropped."""
        with lock:
            new = Session(name, cache=cache, device=device)
            old, ctx.session = ctx.session, new
            old.close()
            chat.reset()
            return new

    ctx = Context(Session(ref, revision, cache=cache, device=device), open_model)
    app = FastAPI(title="Loupe")

    def known(name: str) -> None:
        if name not in ctx.session.structure["tensors"]:
            raise HTTPException(404, f"no tensor {name}")

    @app.get("/api/structure")
    def get_structure() -> dict:
        return ctx.session.structure

    @app.get("/api/tile")
    def get_tile(t: str, l: int, y: int, x: int) -> Response:  # noqa: E741
        known(t)
        data = ctx.session.store.tile(t, l, y, x)
        if data is None:
            return Response(status_code=202)
        return Response(data, media_type="application/octet-stream", headers={"Cache-Control": "no-store"})

    @app.get("/api/value")
    def get_value(t: str, i: int, j: int):
        known(t)
        v = ctx.session.store.value(t, i, j)
        return Response(status_code=202) if v is None else {"value": v}

    @app.get("/api/progress")
    def get_progress() -> dict:
        return ctx.session.store.progress(ctx.session.names)

    @app.get("/api/state")
    def get_state() -> dict:
        return ctx.session.state()

    @app.post("/api/load")
    def load_model() -> dict:
        """Start loading the model into memory for editing and running."""
        ctx.session.live.start()
        return ctx.session.state()

    @app.get("/api/activations")
    def get_activations() -> dict:
        """MLP neuron outputs at the last token of the latest run, layer by layer, as base64 float16."""
        acts = ctx.session.live.activations()
        if not acts:
            return {"layers": 0}
        a = np.stack([v.numpy() for v in acts["values"]]).astype(np.float16)
        return {"layers": a.shape[0], "neurons": a.shape[1], "data": base64.b64encode(a.tobytes()).decode()}

    @app.get("/api/tools")
    def list_tools() -> list:
        return [t.spec() for t in TOOLS.values()]

    @app.post("/api/tools/{name}")
    def call_tool(name: str, args: dict = Body(default={})) -> dict:
        if name not in TOOLS:
            raise HTTPException(404, f"no tool {name}")
        try:
            result = call(ctx, name, args)
        except (TypeError, ValueError, RuntimeError, KeyError, IndexError) as err:
            raise HTTPException(400, f"{type(err).__name__}: {err}") from err
        return {"result": result, "state": ctx.session.state()}

    @app.post("/api/chat")
    def post_chat(text: str = Body(embed=True)) -> dict:
        try:
            events = chat.send(ctx, text)
        except Exception as err:  # missing credentials, network, API errors: show them in the chat
            text = f"{type(err).__name__}: {err}"
            if "authentication" in str(err):
                text = "No Claude credentials: set ANTHROPIC_API_KEY or run `ant auth login`, then restart loupe."
            events = [{"type": "error", "text": text}]
        return {"events": events, "state": ctx.session.state()}

    @app.post("/api/chat/reset")
    def reset_chat() -> dict:
        chat.reset()
        return {}

    if STATIC.exists():
        app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")
    return app
