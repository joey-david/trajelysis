"""The HTTP API behind the viewer, and the built front end."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException, Response
from fastapi.staticfiles import StaticFiles

from loupe.source import Source
from loupe.structure import load_structure
from loupe.tiles import Store

STATIC = Path(__file__).parent / "static"
PREFETCH_LIMIT = 8 << 30  # fetch whole models up to 8 GB in the background; larger ones only as viewed


def create_app(ref: str, revision: str | None = None) -> FastAPI:
    source = Source(ref, revision)
    structure = load_structure(source)
    names = list(structure["tensors"])
    size = sum(source.tensors[n].nbytes for n in names)
    # Models that fit are downloaded whole and prepared in drawing order; tiles asked for on screen jump the queue.
    store = Store(source, whole_files=size <= PREFETCH_LIMIT)
    if store.whole:
        for name in reversed(names):
            store.want(name)
    app = FastAPI(title="Loupe")

    def known(name: str) -> None:
        if name not in structure["tensors"]:
            raise HTTPException(404, f"no tensor {name}")

    @app.get("/api/structure")
    def get_structure() -> dict:
        return structure

    @app.get("/api/tile")
    def get_tile(t: str, l: int, y: int, x: int) -> Response:  # noqa: E741
        known(t)
        data = store.tile(t, l, y, x)
        if data is None:
            return Response(status_code=202)
        return Response(data, media_type="application/octet-stream", headers={"Cache-Control": "no-store"})

    @app.get("/api/stats")
    def get_stats(t: str):
        known(t)
        stats = store.stats(t)
        return Response(status_code=202) if stats is None else stats

    @app.get("/api/value")
    def get_value(t: str, i: int, j: int):
        known(t)
        v = store.value(t, i, j)
        return Response(status_code=202) if v is None else {"value": v}

    @app.get("/api/progress")
    def get_progress() -> dict:
        return store.progress(names)

    if STATIC.exists():
        app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")
    return app
