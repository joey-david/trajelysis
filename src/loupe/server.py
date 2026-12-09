"""The HTTP API behind the viewer, and the built front end.

Read-only map data (structure, tiles, values) has its own endpoints; everything that acts on the model goes
through the tool registry at /api/tools/<name>, which the page, outside agents (shown how by /agent.md) and the
MCP server share.
"""

from __future__ import annotations

import base64
import json
import math
import threading
from pathlib import Path

import numpy as np
from fastapi import Body, FastAPI, HTTPException, Request, Response
from fastapi.responses import PlainTextResponse
from fastapi.staticfiles import StaticFiles

from loupe.concept import lookup
from loupe.session import Session
from loupe.tiles import TILE
from loupe.probes import attention_grid, attribution, word_lens
from loupe.tools import TOOLS, Context, call, guide, open_session, save_session

STATIC = Path(__file__).parent / "static"


def create_app(ref: str, revision: str | None = None, cache: Path | None = None, device: str | None = None) -> FastAPI:
    lock = threading.Lock()

    def open_model(name: str) -> Session:
        """Open another model in place of the current one; its edits are dropped."""
        with lock:
            new = Session(name, cache=cache, device=device)
            old, ctx.session = ctx.session, new
            old.close()
            return new

    ctx = Context(Session(ref, revision, cache=cache, device=device), open_model)
    app = FastAPI(title="Loupe")

    def known(name: str) -> None:
        if name not in ctx.session.structure["tensors"]:
            raise HTTPException(404, f"no tensor {name}")

    @app.get("/api/structure")
    def get_structure() -> dict:
        return ctx.session.structure

    def cropped(t: str, l: int, y: int, x: int) -> np.ndarray | None:  # noqa: E741
        """A ready tile cut to the texels the tensor fills: a small tensor seen whole is one texel, not 256 x 256."""
        store = ctx.session.store
        data = store.tile(t, l, y, x)
        if data is None:
            return None
        l = max(0, min(l, store.top(t)))  # noqa: E741
        rows, cols = store.shape(t)
        h, w = (min(TILE, math.ceil((n - i * TILE * 2 ** l) / 2 ** l)) for n, i in ((rows, y), (cols, x)))
        return np.frombuffer(data, np.float16).reshape(TILE, TILE, 2)[:h, :w]

    @app.post("/api/tiles")
    def post_tiles(items: list[list] = Body()) -> Response:
        """Several ready tiles, [tensor, level, y, x] each, in one reply: a little-endian uint32 giving the length
        of a JSON list of [h, w] per tile (null if not ready), that list, then the tiles' float16 texels in order.
        One reply for many tiles keeps the page from waiting a frame per tile."""
        tiles = [cropped(t, int(l), int(y), int(x)) if t in ctx.session.structure["tensors"] else None for t, l, y, x in items[:256]]  # noqa: E741
        head = json.dumps([list(a.shape[:2]) if a is not None else None for a in tiles]).encode()
        body = b"".join(a.tobytes() for a in tiles if a is not None)
        return Response(len(head).to_bytes(4, "little") + head + body, media_type="application/octet-stream",
                        headers={"Cache-Control": "no-store"})

    @app.post("/api/want")
    def post_want(items: list[list] = Body()) -> list[int]:
        """The tiles the page is missing, as [tensor, level, y, x, priority], most wanted first. Queues the ones not
        ready and returns the indices of those ready to fetch. The page asks again while any are missing; jobs not
        asked for again within a few seconds are dropped."""
        store, names = ctx.session.store, ctx.session.structure["tensors"]
        return [i for i, (t, l, y, x, p) in enumerate(items) if t in names and store.servable(t, int(l), int(y), int(x), float(p))]  # noqa: E741

    @app.get("/api/value")
    def get_value(t: str, i: int, j: int):
        known(t)
        v = ctx.session.store.value(t, i, j)
        return Response(status_code=202) if v is None else {"value": v}

    @app.get("/api/progress")
    def get_progress() -> dict:
        return ctx.session.store.progress()

    @app.get("/api/state")
    def get_state() -> dict:
        return ctx.session.state()

    @app.post("/api/load")
    def load_model() -> dict:
        """Start loading the model into memory for editing and running."""
        ctx.session.live.start()
        return ctx.session.state()

    @app.get("/api/activations")
    def get_activations(role: str = "down") -> dict:
        """At the last token of the latest run, layer by layer, as base64 float16: each MLP neuron's output (role
        "down"), or the size (L2 norm) of each attention head's output (role "o")."""
        acts = ctx.session.live.activations(role)
        if not acts or not acts["values"]:
            return {"layers": 0}
        a = np.stack([v.numpy() for v in acts["values"]])
        if role == "o":
            a = np.linalg.norm(a.reshape(a.shape[0], -1, ctx.session.head_dim), axis=-1)
        return {"layers": a.shape[0], "neurons": a.shape[1], "paths": acts["layers"], "prompt": ctx.session.live.last["prompt"],
                "data": base64.b64encode(a.astype(np.float16).tobytes()).decode()}

    @app.get("/api/answer")
    def get_answer() -> dict:
        """The stepped answer in full for the page: tokens, the stop it is paused at, and the current pass's
        lens readings, head sizes, attention weights and neuron outputs (base64 float16)."""
        st = ctx.session.stepper
        return st.state() if st.thread else {"event": None}

    @app.get("/api/concept")
    def get_concept(text: str, source: str = "weights") -> dict:
        """lookup_concept with every layer's scores, to light the map."""
        try:
            return lookup(ctx.session.live, ctx.session.stepper.history, text, source)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e

    def probe(f, *args):
        try:
            return f(*args)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e

    @app.get("/api/attention")
    def get_attention(layer: int, head: int) -> dict:
        s = ctx.session
        return probe(attention_grid, s.live, s.stepper.ids, layer, head)

    @app.get("/api/wordlens")
    def get_word_lens(text: str) -> dict:
        s = ctx.session
        return probe(word_lens, s.live, s.stepper.ids, s.stepper.history, text)

    @app.get("/api/attribution")
    def get_attribution() -> dict:
        """The attribution tool with every head's and neuron's share, to light the map."""
        s = ctx.session
        return probe(attribution, s.live, s.stepper.ids, s.stepper.history)

    @app.get("/api/session")
    def get_session() -> dict:
        return save_session(ctx)

    @app.post("/api/session")
    def post_session(saved: dict = Body()) -> dict:
        """Open a session file: its model, then its edits replayed."""
        probe(open_session, ctx, saved)
        return ctx.session.state()

    @app.get("/api/flow")
    def get_flow(index: int) -> dict:
        """Flow maps of one layer of the paused pass (see Stepper.flow)."""
        return ctx.session.stepper.flow(index)

    @app.get("/api/tools")
    def list_tools() -> list:
        return [t.spec() for t in TOOLS.values()]

    def run_tool(name: str, args: dict):
        if name not in TOOLS:
            raise HTTPException(404, f"no tool {name}")
        try:
            return call(ctx, name, args)
        except (TypeError, ValueError, RuntimeError, KeyError, IndexError) as err:
            raise HTTPException(400, f"{name}: {type(err).__name__}: {err}") from err

    @app.post("/api/tools/{name}")
    def call_tool(name: str, args: dict = Body(default={}), state: bool = False):
        """The tool's result; with ?state=1 (the page) also the edits in force and tile versions."""
        result = run_tool(name, args)
        return {"result": result, "state": ctx.session.state()} if state else result

    @app.post("/api/batch")
    def call_batch(calls: list[dict] = Body()) -> list:
        """Several tool calls in order, in one request; the first error stops the rest."""
        return [run_tool(c["tool"], c.get("args", {})) for c in calls]

    @app.get("/agent.md", response_class=PlainTextResponse)
    def agent_guide(request: Request) -> str:
        return guide(ctx, str(request.base_url).rstrip("/"))

    if STATIC.exists():
        app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")
    return app
