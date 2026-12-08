"""The model in memory, and the edits made to it.

Three kinds of edit, all undoable:
- weights: a block of a parameter is replaced in place (set, scaled, shifted, or computed, as when kv heads are
  merged); the old values are kept;
- activations: the input of a linear layer is scaled or clamped over a range of features by a forward hook. On
  an MLP's down projection a feature is one neuron; on attention's output projection a range is one head;
- layers: the layer stack is rebuilt in a new order, which can skip, repeat or reorder layers.

The unedited model's outputs are computed by setting the edits aside for one run, so no second copy is needed.
The model loads on first use, so a model can be viewed without being held in memory.
"""

from __future__ import annotations

import copy
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from loupe.source import Source

WEIGHT_OPS = ("scale", "set", "add")
ACTIVATION_OPS = ("scale", "clamp")


@dataclass
class Edit:
    kind: str  # "weights", "activation" or "layers"
    label: str
    target: str  # checkpoint tensor name (weights) or module path
    rows: tuple[int, int] = (0, 0)
    cols: tuple[int, int] = (0, 0)  # weights: columns; activation: input features
    op: str = ""
    value: float = 0.0
    old: torch.Tensor | None = field(default=None, repr=False)
    new: torch.Tensor | None = field(default=None, repr=False)
    hook: object = field(default=None, repr=False)
    order: list[int] | None = None  # layers: the new order, and the one it replaced
    before: list[int] | None = None

    def public(self) -> dict:
        out = {"kind": self.kind, "label": self.label, "target": self.target}
        if self.kind == "layers":
            return {**out, "order": self.order}
        out.update(op=self.op, value=self.value, cols=list(self.cols))
        if self.kind == "weights":
            out["rows"] = list(self.rows)
        return out


def default_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


def as_linear(module: nn.Module) -> torch.Tensor:
    """A projection's weight as [out, in]: nn.Linear stores it so, GPT-2's Conv1D transposed."""
    w = module.weight.data
    return w.T if type(module).__name__ == "Conv1D" else w


class Live:
    def __init__(self, source: Source, params: dict[str, str], stack: str | None, layers: list[dict],
                 final_norm: str | None, device: str | None = None):
        self.params = params  # checkpoint name -> parameter path
        self.stack = stack  # the layer list's module path, and each layer's modules by role (see Session)
        self.layers = layers
        self.final_norm = final_norm
        self.device = device or default_device()
        self.name = str(source.root) if source.local else source.ref
        self.revision = None if source.local else source.revision
        self.edits: list[Edit] = []
        self.lock = threading.RLock()
        self.started = False
        self.ready = threading.Event()
        self.error: str | None = None
        self.bypass = False  # while true, hooks leave the model alone
        self.baseline: dict[tuple[str, int], dict] = {}
        self.last: dict | None = None  # the latest edited run: prompt tokens and MLP activations
        self.runs = 0
        # While a stepped answer is inside a pass, the layer loop is under way: a new order waits for the next pass.
        self.mid_pass = False
        self.pending: list[int] | None = None

    # ---------- loading ----------

    def start(self) -> None:
        with self.lock:
            if not self.started:
                self.started = True
                threading.Thread(target=self._load, daemon=True).start()

    def _load(self) -> None:
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.name, revision=self.revision)
            model = AutoModelForCausalLM.from_pretrained(self.name, revision=self.revision, dtype=torch.bfloat16)
            self.model = model.to(self.device).eval()
            self.blocks = self.model.get_submodule(self.stack) if self.stack else None  # the layers as loaded
            self.order = list(range(len(self.blocks))) if self.blocks is not None else []
            self.types = getattr(self.model.config, "layer_types", None)  # each layer's attention type, by position
        except Exception as err:
            self.error = f"{type(err).__name__}: {err}"
        finally:
            self.ready.set()

    def wait(self) -> None:
        self.start()
        self.ready.wait()
        if self.error:
            raise RuntimeError(self.error)

    def status(self) -> dict:
        state = "error" if self.error else "ready" if self.ready.is_set() else "loading" if self.started else "idle"
        return {"state": state, "device": self.device, "error": self.error}

    def close(self) -> None:
        """Free the model's memory (when switching models)."""
        with self.lock:
            self.model = None
            if self.device == "mps":
                torch.mps.empty_cache()

    def module(self, path: str) -> nn.Module:
        """A module by its path in the model as loaded, so layer i stays layer i however the stack is reordered."""
        if self.blocks is not None and path.startswith(f"{self.stack}."):
            index, _, rest = path[len(self.stack) + 1:].partition(".")
            return self.blocks[int(index)].get_submodule(rest)
        return self.model.get_submodule(path)

    def linear(self, path: str) -> torch.Tensor:
        return as_linear(self.module(path))

    def matrix(self, tensor: str) -> torch.Tensor:
        """A parameter as the matrix the viewer draws: vectors as one row, leading axes merged."""
        owner, _, name = self.params[tensor].rpartition(".")
        p = getattr(self.module(owner), name).data
        return p.view(1, -1) if p.dim() == 1 else p.view(-1, p.shape[-1])

    # ---------- editing ----------

    def edit_weights(self, tensor: str, rows: tuple[int, int], cols: tuple[int, int], op: str, value, label: str) -> Edit:
        """Scale, set or add `value` over a block of a weight; op "replace" sets it to an array of the block's shape."""
        if op not in (*WEIGHT_OPS, "replace"):
            raise ValueError(f"op must be one of {WEIGHT_OPS}")
        self.wait()
        with self.lock:
            block = self.matrix(tensor)[rows[0]:rows[1], cols[0]:cols[1]]
            if block.numel() == 0:
                raise ValueError("empty region")
            old = block.clone()
            new = {"scale": lambda: old * value, "set": lambda: torch.full_like(old, value), "add": lambda: old + value,
                   "replace": lambda: value.to(old)}[op]()
            block.copy_(new)
            e = Edit("weights", label, tensor, rows, cols, op, 0.0 if op == "replace" else value, old=old, new=block.clone())
            self.edits.append(e)
            return e

    def edit_activation(self, module: str, cols: tuple[int, int], op: str, value: float, label: str) -> Edit:
        """Scale or clamp input features cols[0]..cols[1] of a linear layer on every forward pass."""
        if op not in ACTIVATION_OPS:
            raise ValueError(f"op must be one of {ACTIVATION_OPS}")
        self.wait()
        with self.lock:
            layer = self.module(module)
            width = as_linear(layer).shape[1]
            if not 0 <= cols[0] < cols[1] <= width:
                raise ValueError(f"features must lie in 0..{width}")

            def change(mod, args):
                if self.bypass:
                    return None
                x = args[0].clone()
                x[..., cols[0]:cols[1]] = x[..., cols[0]:cols[1]] * value if op == "scale" else value
                return (x, *args[1:])

            e = Edit("activation", label, module, cols=cols, op=op, value=value, hook=layer.register_forward_pre_hook(change, prepend=True))  # before anything that watches
            self.edits.append(e)
            return e

    def _arrange(self, order: list[int]) -> None:
        """Rebuild the layer stack from the loaded layers in this order. Models loop over their layer list up to
        config.num_hidden_layers and look up each position's attention type, so those follow."""
        parent, _, name = self.stack.rpartition(".")
        setattr(self.model.get_submodule(parent) if parent else self.model, name, nn.ModuleList([self.blocks[i] for i in order]))
        self.model.config.num_hidden_layers = len(order)
        if self.types is not None:
            self.model.config.layer_types = [self.types[i] for i in order]
        self.order = list(order)

    def _reorder(self, order: list[int]) -> None:
        if self.mid_pass:
            self.pending = list(order)
        else:
            self._arrange(order)

    def set_order(self, order: list[int], label: str) -> Edit:
        """Run the layers in a new order: leave some out, repeat or swap them."""
        self.wait()
        with self.lock:
            if self.blocks is None:
                raise ValueError("this model has no layer stack that Loupe recognises")
            if not order or not all(0 <= i < len(self.blocks) for i in order):
                raise ValueError(f"layers must lie in 0..{len(self.blocks) - 1}, at least one")
            e = Edit("layers", label, self.stack, order=list(order), before=self.pending or self.order)
            self._reorder(order)
            self.edits.append(e)
            return e

    def undo(self) -> Edit | None:
        with self.lock:
            if not self.edits:
                return None
            e = self.edits.pop()
            if e.kind == "weights":
                self.matrix(e.target)[e.rows[0]:e.rows[1], e.cols[0]:e.cols[1]].copy_(e.old)
            elif e.kind == "layers":
                self._reorder(e.before)
            else:
                e.hook.remove()
            return e

    def region(self, e: Edit) -> torch.Tensor:
        """A weight edit's region as it now stands, as float32 on the CPU."""
        return self.matrix(e.target)[e.rows[0]:e.rows[1], e.cols[0]:e.cols[1]].float().cpu()

    @contextmanager
    def suspended(self):
        """Run the model as it was before any edit."""
        with self.lock:
            weights = [e for e in self.edits if e.kind == "weights"]
            for e in reversed(weights):
                self.matrix(e.target)[e.rows[0]:e.rows[1], e.cols[0]:e.cols[1]].copy_(e.old)
            self.bypass = True
            order = self.order
            if self.blocks is not None:
                self._arrange(range(len(self.blocks)))
            try:
                yield
            finally:
                self.bypass = False
                if self.blocks is not None:
                    self._arrange(order)
                for e in weights:
                    self.matrix(e.target)[e.rows[0]:e.rows[1], e.cols[0]:e.cols[1]].copy_(e.new)

    # ---------- running ----------

    @torch.no_grad()
    def _outputs(self, prompt: str, tokens: int, record: bool = False) -> dict:
        ids = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        acts: dict[str, torch.Tensor] = {}
        hooks = []
        if record:  # what each MLP neuron and attention head puts out at each prompt token: the input of down and o
            for name in {layer[r] for layer in self.layers for r in ("down", "o") if r in layer}:
                hooks.append(self.module(name).register_forward_pre_hook(
                    lambda mod, args, name=name: acts.__setitem__(name, args[0][0].float().cpu())))
        # A layer run twice would share one slot of the key-value cache, so a reordered stack runs without it.
        cache = self.order == list(range(len(self.order)))
        try:
            logp = torch.log_softmax(self.model(**ids, use_cache=cache).logits[0, -1].float(), -1).cpu()
        finally:
            for h in hooks:
                h.remove()
        out = self.model.generate(**ids, max_new_tokens=tokens, do_sample=False, use_cache=cache,
                                  pad_token_id=self.tokenizer.eos_token_id)
        result = {"logp": logp, "text": self.tokenizer.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)}
        if record:
            result["tokens"] = [self.tokenizer.decode([int(t)]) for t in ids["input_ids"][0]]
            result["acts"] = acts
        return result

    def run(self, prompt: str, tokens: int = 24, top: int = 8) -> dict:
        """Next-token probabilities and a greedy continuation, before and after the edits."""
        self.wait()
        with self.lock:
            key = (prompt, tokens)
            if key not in self.baseline:
                with self.suspended():
                    self.baseline[key] = self._outputs(prompt, tokens)
            before = self.baseline[key]
            after = self._outputs(prompt, tokens, record=True)
            self.last = {"prompt": prompt, "tokens": after["tokens"], "acts": after["acts"]}
            self.runs += 1
        p, q = before["logp"], after["logp"]
        ids = torch.cat([p.topk(top).indices, q.topk(top).indices]).unique()
        rows = [{"token": self.tokenizer.decode([int(i)]), "before": float(p[i].exp()), "after": float(q[i].exp())} for i in ids]
        rows.sort(key=lambda r: -max(r["before"], r["after"]))
        kl = float((p.exp() * (p - q)).sum())
        return {"rows": rows[:top + 2], "kl": max(kl, 0.0), "before": before["text"], "after": after["text"], "tokens": after["tokens"]}

    def activations(self, role: str = "down") -> dict | None:
        """At the last prompt token of the latest run, each layer's neuron outputs (role "down") or attention
        outputs before the output projection (role "o"), as float32 arrays; layers that lack the role or did not run
        are left out."""
        if not self.last:
            return None
        paths = [layer[role] for layer in self.layers if layer.get(role) in self.last["acts"]]
        return {"layers": paths, "values": [self.last["acts"][p][-1] for p in paths]}

    @torch.no_grad()
    def neuron(self, layer: dict, i: int, top: int = 12) -> dict:
        """What MLP neuron i of a layer writes, read through the unembedding, and how it fired on the last prompt."""
        self.wait()
        with self.lock:
            down = self.linear(layer["down"])[:, i].float()
            norm = self.module(self.final_norm) if self.final_norm else None
            direction = down * norm.weight.float() if norm is not None else down
            logits = self.model.get_output_embeddings().weight.float() @ direction
            up, dn = logits.topk(top), (-logits).topk(top)
            word = lambda j: self.tokenizer.decode([int(j)])  # noqa: E731
            out = {
                "promotes": [[word(j), float(v)] for v, j in zip(up.values, up.indices)],
                "suppresses": [[word(j), float(-v)] for v, j in zip(dn.values, dn.indices)],
                "down_norm": float(down.norm()),
                **{f"{r}_norm": float(self.linear(layer[r])[i].float().norm()) for r in ("gate", "up", "gate_up") if r in layer},
            }
            if self.last and layer["down"] in self.last["acts"]:
                out["tokens"] = self.last["tokens"]
                out["acts"] = self.last["acts"][layer["down"]][:, i].tolist()
            return out

    def export(self, folder: Path) -> Path:
        """Save the edited model for transformers: weight edits are in the weights, scaled neurons and heads are
        folded into the next projection's columns, and the layers are saved in their new order. Clamps cannot be
        saved."""
        self.wait()
        with self.lock:
            if any(e.kind == "activation" and e.op == "clamp" for e in self.edits):
                raise ValueError("clamped activations cannot be saved as weights; undo them first")
            folded = [e for e in self.edits if e.kind == "activation"]
            olds = []
            for e in folded:  # scaling a linear layer's input features is scaling its weight columns
                w = self.linear(e.target)
                olds.append(w[:, e.cols[0]:e.cols[1]].clone())
                w[:, e.cols[0]:e.cols[1]] *= e.value
            order = self.order
            if self.blocks is not None:
                # A repeated layer is saved as its own copy, since a checkpoint cannot share one layer twice.
                seen: set[int] = set()
                copies = [self.blocks[i] if i not in seen and not seen.add(i) else copy.deepcopy(self.blocks[i]) for i in order]
                parent, _, name = self.stack.rpartition(".")
                setattr(self.model.get_submodule(parent) if parent else self.model, name, nn.ModuleList(copies))
            self.bypass = True  # hooks must not run while saving, nor be saved
            try:
                self.model.save_pretrained(folder)
                self.tokenizer.save_pretrained(folder)
            finally:
                self.bypass = False
                if self.blocks is not None:
                    self._arrange(order)
                for e, old in zip(folded, olds):
                    self.linear(e.target)[:, e.cols[0]:e.cols[1]] = old
            return folder
