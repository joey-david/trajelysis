"""One open model: its files, structure, tiles and live copy, and the edits that keep them in step."""

from __future__ import annotations

from pathlib import Path

from loupe.live import Edit, Live
from loupe.source import Source
from loupe.structure import load_structure
from loupe.tiles import Store

PREFETCH_LIMIT = 8 << 30  # download whole models up to 8 GB in the background; larger ones only as viewed


def walk(node: dict):
    yield node
    for child in node["children"]:
        yield from walk(child)


class Session:
    def __init__(self, ref: str, revision: str | None = None, cache: Path | None = None, device: str | None = None):
        self.source = Source(ref, revision)
        self.structure = load_structure(self.source)
        self.names = list(self.structure["tensors"])
        size = sum(self.source.tensors[n].nbytes for n in self.names)
        # Models that fit are downloaded whole and prepared in drawing order; tiles asked for on screen jump the queue.
        self.store = Store(self.source, cache=cache, whole_files=size <= PREFETCH_LIMIT)
        if self.store.whole:
            for name in reversed(self.names):
                self.store.want(name)
        nodes = list(walk(self.structure["root"]))
        params = {t["tensor"]: f"{n['path']}.{t['role']}" for n in nodes for t in n["tensors"] if not t["tied"]}
        self.live = Live(self.source, params, device)
        # Each layer's attention and MLP module paths, in order.
        self.layers = []
        for block in (n for n in nodes if n["kind"] == "block"):
            kinds = {c["kind"]: c["path"] for c in block["children"]}
            self.layers.append({"path": block["path"], "attention": kinds.get("attention"), "mlp": kinds.get("mlp")})
        config = self.structure["model"]["config"]
        self.head_dim = int(config.get("head_dim") or config["hidden_size"] // config["num_attention_heads"])

    @property
    def ref(self) -> str:
        return self.source.ref

    def layer(self, i: int) -> dict:
        if not 0 <= i < len(self.layers):
            raise ValueError(f"layer must lie in 0..{len(self.layers) - 1}")
        return self.layers[i]

    # ---------- edits that keep the tiles in step ----------

    def edit_weights(self, tensor: str, rows: list[int], cols: list[int], op: str, value: float, label: str = "") -> Edit:
        if tensor not in self.structure["tensors"]:
            raise ValueError(f"no tensor {tensor}")
        e = self.live.edit_weights(tensor, tuple(rows), tuple(cols), op, value, label or f"{op} {value:g} {tensor}[{rows[0]}:{rows[1]}, {cols[0]}:{cols[1]}]")
        self.store.patch(tensor, e.rows, e.cols, self.live.region(e).numpy())
        return e

    def undo(self) -> Edit | None:
        e = self.live.undo()
        if e and e.kind == "weights":
            self.store.patch(e.target, e.rows, e.cols, None)
        return e

    def state(self) -> dict:
        return {
            "model": self.ref,
            "live": self.live.status(),
            "edits": [e.public() for e in self.live.edits],
            "versions": {t: v for t, v in self.store.versions.items() if v},
        }

    def close(self) -> None:
        self.store.close()
        self.live.close()
