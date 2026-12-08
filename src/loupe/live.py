"""The model in memory, and the edits made to it.

Three kinds of edit, all undoable:
- weights: a block of a parameter is set, scaled or shifted in place; the old values are kept;
- activations: the input of a linear layer is scaled or clamped over a range of features by a forward hook. On
  an MLP's down projection a feature is one neuron; on attention's output projection a range is one head;
- skip: a forward hook hands a layer's input straight on, as if the layer were removed.

The unedited model's outputs are computed by setting the edits aside for one run, so no second copy is needed.
The model loads on first use, so a model can be viewed without being held in memory.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from loupe.source import Source

WEIGHT_OPS = ("scale", "set", "add")
ACTIVATION_OPS = ("scale", "clamp")


@dataclass
class Edit:
    kind: str  # "weights", "activation" or "skip"
    label: str
    target: str  # checkpoint tensor name (weights) or module path
    rows: tuple[int, int] = (0, 0)
    cols: tuple[int, int] = (0, 0)  # weights: columns; activation: input features
    op: str = ""
    value: float = 0.0
    old: torch.Tensor | None = field(default=None, repr=False)
    new: torch.Tensor | None = field(default=None, repr=False)
    hook: object = field(default=None, repr=False)

    def public(self) -> dict:
        out = {"kind": self.kind, "label": self.label, "target": self.target, "op": self.op, "value": self.value}
        if self.kind != "skip":
            out["cols"] = list(self.cols)
        if self.kind == "weights":
            out["rows"] = list(self.rows)
        return out


def default_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


class Live:
    def __init__(self, source: Source, params: dict[str, str], device: str | None = None):
        self.params = params  # checkpoint name -> parameter path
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
            self.mlps = [n for n, m in self.model.named_modules() if n.endswith("mlp.down_proj")]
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

    def matrix(self, tensor: str) -> torch.Tensor:
        """A parameter as the matrix the viewer draws: vectors as one row, leading axes merged."""
        p = self.model.get_parameter(self.params[tensor]).data
        return p.view(1, -1) if p.dim() == 1 else p.view(-1, p.shape[-1])

    # ---------- editing ----------

    def edit_weights(self, tensor: str, rows: tuple[int, int], cols: tuple[int, int], op: str, value: float, label: str) -> Edit:
        if op not in WEIGHT_OPS:
            raise ValueError(f"op must be one of {WEIGHT_OPS}")
        self.wait()
        with self.lock:
            block = self.matrix(tensor)[rows[0]:rows[1], cols[0]:cols[1]]
            if block.numel() == 0:
                raise ValueError("empty region")
            old = block.clone()
            block.copy_({"scale": old * value, "set": torch.full_like(old, value), "add": old + value}[op])
            e = Edit("weights", label, tensor, rows, cols, op, value, old=old, new=block.clone())
            self.edits.append(e)
            return e

    def edit_activation(self, module: str, cols: tuple[int, int], op: str, value: float, label: str) -> Edit:
        """Scale or clamp input features cols[0]..cols[1] of a linear layer on every forward pass."""
        if op not in ACTIVATION_OPS:
            raise ValueError(f"op must be one of {ACTIVATION_OPS}")
        self.wait()
        with self.lock:
            layer = self.model.get_submodule(module)
            if not 0 <= cols[0] < cols[1] <= layer.in_features:
                raise ValueError(f"features must lie in 0..{layer.in_features}")

            def change(mod, args):
                if self.bypass:
                    return None
                x = args[0].clone()
                x[..., cols[0]:cols[1]] = x[..., cols[0]:cols[1]] * value if op == "scale" else value
                return (x, *args[1:])

            e = Edit("activation", label, module, cols=cols, op=op, value=value, hook=layer.register_forward_pre_hook(change))
            self.edits.append(e)
            return e

    def skip(self, block: str, label: str) -> Edit:
        self.wait()
        with self.lock:
            layer = self.model.get_submodule(block)

            def hand_on(module, args, kwargs, output):
                if self.bypass:
                    return output
                return args[0] if args else kwargs["hidden_states"]

            e = Edit("skip", label, block, hook=layer.register_forward_hook(hand_on, with_kwargs=True))
            self.edits.append(e)
            return e

    def undo(self) -> Edit | None:
        with self.lock:
            if not self.edits:
                return None
            e = self.edits.pop()
            if e.kind == "weights":
                self.matrix(e.target)[e.rows[0]:e.rows[1], e.cols[0]:e.cols[1]].copy_(e.old)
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
            try:
                yield
            finally:
                self.bypass = False
                for e in weights:
                    self.matrix(e.target)[e.rows[0]:e.rows[1], e.cols[0]:e.cols[1]].copy_(e.new)

    # ---------- running ----------

    @torch.no_grad()
    def _outputs(self, prompt: str, tokens: int, record: bool = False) -> dict:
        ids = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        acts: dict[str, torch.Tensor] = {}
        hooks = []
        if record:  # what each MLP neuron puts out at each prompt token: the input of its down projection
            for name in self.mlps:
                hooks.append(self.model.get_submodule(name).register_forward_pre_hook(
                    lambda mod, args, name=name: acts.__setitem__(name, args[0][0].float().cpu())))
        try:
            logp = torch.log_softmax(self.model(**ids).logits[0, -1].float(), -1).cpu()
        finally:
            for h in hooks:
                h.remove()
        out = self.model.generate(**ids, max_new_tokens=tokens, do_sample=False, pad_token_id=self.tokenizer.eos_token_id)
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
        p, q = before["logp"], after["logp"]
        ids = torch.cat([p.topk(top).indices, q.topk(top).indices]).unique()
        rows = [{"token": self.tokenizer.decode([int(i)]), "before": float(p[i].exp()), "after": float(q[i].exp())} for i in ids]
        rows.sort(key=lambda r: -max(r["before"], r["after"]))
        kl = float((p.exp() * (p - q)).sum())
        return {"rows": rows[:top + 2], "kl": max(kl, 0.0), "before": before["text"], "after": after["text"], "tokens": after["tokens"]}

    def activations(self) -> dict | None:
        """Each layer's MLP neuron outputs at the last prompt token of the latest run, as float32 arrays."""
        if not self.last:
            return None
        return {"layers": list(self.last["acts"]), "values": [a[-1] for a in self.last["acts"].values()]}

    @torch.no_grad()
    def neuron(self, mlp: str, i: int, top: int = 12) -> dict:
        """What MLP neuron i of a layer writes, read through the unembedding, and how it fired on the last prompt."""
        self.wait()
        with self.lock:
            down = self.model.get_submodule(f"{mlp}.down_proj").weight[:, i].float()
            norm = getattr(self.model.model, "norm", None)
            direction = down * norm.weight.float() if norm is not None else down
            logits = self.model.get_output_embeddings().weight.float() @ direction
            up, dn = logits.topk(top), (-logits).topk(top)
            word = lambda j: self.tokenizer.decode([int(j)])  # noqa: E731
            out = {
                "promotes": [[word(j), float(v)] for v, j in zip(up.values, up.indices)],
                "suppresses": [[word(j), float(-v)] for v, j in zip(dn.values, dn.indices)],
                "down_norm": float(down.norm()),
                "gate_norm": float(self.model.get_submodule(f"{mlp}.gate_proj").weight[i].float().norm()),
                "up_norm": float(self.model.get_submodule(f"{mlp}.up_proj").weight[i].float().norm()),
            }
            if self.last and f"{mlp}.down_proj" in self.last["acts"]:
                out["tokens"] = self.last["tokens"]
                out["acts"] = self.last["acts"][f"{mlp}.down_proj"][:, i].tolist()
            return out

    def export(self, folder: Path) -> Path:
        """Save the edited model for transformers: weight edits are in the weights, scaled neurons and heads are
        folded into the next projection's columns, and skipped layers are left out. Clamps cannot be saved."""
        self.wait()
        with self.lock:
            if any(e.kind == "activation" and e.op == "clamp" for e in self.edits):
                raise ValueError("clamped activations cannot be saved as weights; undo them first")
            folded = [e for e in self.edits if e.kind == "activation"]
            olds = []
            for e in folded:  # scaling a linear layer's input features is scaling its weight columns
                w = self.model.get_submodule(e.target).weight.data
                olds.append(w[:, e.cols[0]:e.cols[1]].clone())
                w[:, e.cols[0]:e.cols[1]] *= e.value
            skipped = {e.target for e in self.edits if e.kind == "skip"}
            stack, config = self.model.model.layers, self.model.config
            saved = (config.num_hidden_layers, getattr(config, "layer_types", None))
            keep = [i for i in range(len(stack)) if f"model.layers.{i}" not in skipped]
            self.model.model.layers = torch.nn.ModuleList([stack[i] for i in keep])
            config.num_hidden_layers = len(keep)
            if saved[1] is not None:
                config.layer_types = [saved[1][i] for i in keep]
            self.bypass = True  # hooks must not run while saving, nor be saved
            try:
                self.model.save_pretrained(folder)
                self.tokenizer.save_pretrained(folder)
            finally:
                self.bypass = False
                self.model.model.layers = stack
                config.num_hidden_layers, config.layer_types = saved
                for e, old in zip(folded, olds):
                    self.model.get_submodule(e.target).weight.data[:, e.cols[0]:e.cols[1]] = old
            return folder
