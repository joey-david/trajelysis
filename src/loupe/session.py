"""One open model: its files, structure, tiles and live copy, and the edits that keep them in step."""

from __future__ import annotations

from pathlib import Path

from loupe.live import Edit, Live
from loupe.source import Source
from loupe.stepper import Stepper
from loupe.structure import load_structure, walk
from loupe.tiles import Store


class Session:
    def __init__(self, ref: str, revision: str | None = None, cache: Path | None = None, device: str | None = None):
        self.source = Source(ref, revision)
        self.structure = load_structure(self.source)
        self.names = list(self.structure["tensors"])
        # Nothing is downloaded up front: tiles are read as they come on screen, at the detail shown.
        self.store = Store(self.source, cache=cache)
        nodes = list(walk(self.structure["root"]))
        # Checkpoint tensors the model in memory holds as they are; grafted ones (fused MoE experts) are view-only.
        params = {t["tensor"]: f"{n['path']}.{t['role']}" for n in nodes if not n.get("loose") for t in n["tensors"] if not t["tied"]}
        # Each layer's modules by role: o and down take heads and neurons in, so edits to those act on their input.
        stack = next((n for n in nodes if n["kind"] == "stack" and any(c["kind"] == "block" for c in n["children"])), None)
        self.layers = []
        for block in stack["children"] if stack else []:
            roles = {n["role"]: n["path"] for n in walk(block) if n.get("role") and not n.get("loose")}
            parts = {c["kind"]: c["path"] for c in block["children"] if c["kind"] in ("attention", "mlp")}
            self.layers.append({"path": block["path"], **parts, **roles})
        final = [n["path"] for n in nodes if n["kind"] == "norm" and not (stack and n["path"].startswith(stack["path"]))]
        self.live = Live(self.source, params, stack["path"] if stack else None, self.layers, final[-1] if final else None, device)
        self.stepper = Stepper(self.live)
        self.log: list[dict] = []  # the editing tool calls made, in order: replaying them rebuilds the edits
        config = self.structure["model"]["config"]
        self.head_dim = int(config.get("head_dim") or config["hidden_size"] // config["num_attention_heads"])
        self.neurons = next((n["groups"]["count"] for n in nodes if n.get("role") == "down" and "groups" in n), 0)

    @property
    def ref(self) -> str:
        return self.source.ref

    def layer(self, i: int, role: str | None = None) -> dict:
        """Layer i's module paths by role; with `role`, that module's path, which must exist."""
        if not 0 <= i < len(self.layers):
            raise ValueError(f"layer must lie in 0..{len(self.layers) - 1}")
        if role and role not in self.layers[i]:
            raise ValueError(f"layer {i} has no {role} projection that Loupe recognises")
        return self.layers[i][role] if role else self.layers[i]

    def tensor_of(self, module: str) -> str:
        """The checkpoint name of a module's weight."""
        return next(t for t, path in self.live.params.items() if path == f"{module}.weight")

    # ---------- edits that keep the tiles in step ----------

    def edit_weights(self, tensor: str, rows: list[int], cols: list[int], op: str, value, label: str = "") -> Edit:
        if tensor not in self.structure["tensors"]:
            raise ValueError(f"no tensor {tensor}")
        if tensor not in self.live.params:
            raise ValueError(f"{tensor} is view-only: transformers holds these experts fused, not as stored")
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
            "run": {"n": self.live.runs, "prompt": self.live.last["prompt"]} if self.live.last else None,
        }

    def close(self) -> None:
        self.stepper.close()
        self.store.close()
        self.live.close()
