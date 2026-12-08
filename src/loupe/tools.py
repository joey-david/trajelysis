"""What an agent (or the page's own buttons) can do to the open model, as named tools with JSON schemas.

The same registry backs the page's buttons, the HTTP API that outside agents call (described to them by `guide`)
and the MCP server, so every client sees the same operations and every edit goes through the session, which
keeps the map in step with the model.
"""

from __future__ import annotations

import itertools
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
from huggingface_hub import HfApi

from loupe.session import Session

EXPORTS = Path.home() / "loupe-exports"


class Context:
    """What tools act on: the open session, and a way to open another model."""

    def __init__(self, session: Session, open_model: Callable[[str], Session]):
        self.session = session
        self.open_model = open_model


@dataclass
class Tool:
    name: str
    description: str
    schema: dict
    run: Callable[..., Any]

    def spec(self) -> dict:
        return {"name": self.name, "description": self.description, "input_schema": self.schema}


def obj(required: list[str] | None = None, **props) -> dict:
    return {"type": "object", "properties": props, "required": required or [], "additionalProperties": False}


INT = {"type": "integer"}
NUM = {"type": "number"}
STR = {"type": "string"}
INTS = {"type": "array", "items": INT}
SPAN = {"type": "array", "items": INT, "minItems": 2, "maxItems": 2, "description": "[start, end), end excluded"}


def runs(indices: list[int]) -> list[tuple[int, int]]:
    """Sorted unique indices as half-open runs: [1, 2, 3, 7] -> [(1, 4), (7, 8)]."""
    out = []
    for _, group in itertools.groupby(enumerate(sorted(set(indices))), lambda p: p[1] - p[0]):
        g = [i for _, i in group]
        out.append((g[0], g[-1] + 1))
    return out


# ---------- implementations ----------

def describe_model(ctx: Context) -> dict:
    s = ctx.session
    c = s.structure["model"]["config"]
    first = s.layers[0] if s.layers else {}
    return {
        "model": s.ref, "architecture": s.structure["model"]["arch"], "parameters": s.structure["model"]["params"],
        "layers": len(s.layers), "hidden_size": c.get("hidden_size"), "mlp_neurons_per_layer": c.get("intermediate_size"),
        "attention_heads": c.get("num_attention_heads"), "kv_heads": c.get("num_key_value_heads"), "head_dim": s.head_dim,
        "vocab_size": c.get("vocab_size"), "tied_embeddings": c.get("tie_word_embeddings"),
        "layer_modules_example": first, "live": s.live.status(),
        "notes": "Weights are drawn as matrices [out_features, in_features]. MLP neuron i of a layer is row i of "
                 "gate_proj and up_proj and column i of down_proj. Head h is rows h*head_dim..(h+1)*head_dim of q_proj "
                 "and the same columns of o_proj.",
    }


def list_tensors(ctx: Context, match: str = "", limit: int = 100) -> list:
    rx = re.compile(match) if match else None
    t = ctx.session.structure["tensors"]
    return [{"name": n, "shape": v["shape"]} for n, v in t.items() if not rx or rx.search(n)][:limit]


def edit_weights(ctx: Context, tensor: str, rows: list[int], cols: list[int], op: str, value: float) -> dict:
    return ctx.session.edit_weights(tensor, rows, cols, op, value).public()


def edit_neurons(ctx: Context, layer: int, neurons: list[int], op: str, value: float) -> list:
    """One activation edit per run of consecutive neurons."""
    s = ctx.session
    module = f"{s.layer(layer)['mlp']}.down_proj"
    out = []
    for a, b in runs(neurons):
        name = f"neuron {a}" if b == a + 1 else f"neurons {a}–{b - 1}"
        verb = "zero" if op == "scale" and value == 0 else f"{op} {value:g}"
        out.append(s.live.edit_activation(module, (a, b), op, value, f"{verb} layer {layer} {name}").public())
    return out


def edit_heads(ctx: Context, layer: int, heads: list[int], op: str, value: float) -> list:
    s = ctx.session
    module = f"{s.layer(layer)['attention']}.o_proj"
    out = []
    for a, b in runs(heads):
        name = f"head {a}" if b == a + 1 else f"heads {a}–{b - 1}"
        verb = "zero" if op == "scale" and value == 0 else f"{op} {value:g}"
        out.append(s.live.edit_activation(module, (a * s.head_dim, b * s.head_dim), op, value, f"{verb} layer {layer} {name}").public())
    return out


def skip_layers(ctx: Context, layers: list[int]) -> list:
    s = ctx.session
    return [s.live.skip(s.layer(i)["path"], f"skip layer {i}").public() for i in sorted(set(layers))]


def undo(ctx: Context, steps: int = 1) -> list:
    done = []
    for _ in range(max(1, steps)):
        e = ctx.session.undo()
        if not e:
            break
        done.append(e.label)
    return done


def list_edits(ctx: Context) -> list:
    return [e.public() for e in ctx.session.live.edits]


def run(ctx: Context, prompt: str, tokens: int = 24) -> dict:
    return ctx.session.live.run(prompt, max(1, min(tokens, 200)))


def top_neurons(ctx: Context, layer: int, k: int = 20, by: str = "activation") -> list:
    """The k neurons of a layer with the largest |activation| at the last token of the latest run, or the
    largest down_proj column norm."""
    s = ctx.session
    mlp = s.layer(layer)["mlp"]
    if by == "activation":
        acts = s.live.activations()
        if not acts:
            raise ValueError("no run yet: call run first")
        v = acts["values"][acts["layers"].index(f"{mlp}.down_proj")].numpy()
    elif by == "down_norm":
        s.live.wait()
        v = s.live.model.get_submodule(f"{mlp}.down_proj").weight.float().norm(dim=0).cpu().numpy()
    else:
        raise ValueError("by must be 'activation' or 'down_norm'")
    order = np.argsort(-np.abs(v))[:k]
    return [{"neuron": int(i), by: float(v[i])} for i in order]


def neuron_info(ctx: Context, layer: int, neuron: int) -> dict:
    s = ctx.session
    return {"layer": layer, "neuron": neuron, **s.live.neuron(s.layer(layer)["mlp"], neuron)}


def export(ctx: Context, name: str = "") -> dict:
    s = ctx.session
    stem = name or f"{s.ref.split('/')[-1]}-edited"
    folder = EXPORTS / stem
    n = 1
    while folder.exists():
        n += 1
        folder = EXPORTS / f"{stem}-{n}"
    return {"folder": str(s.live.export(folder))}


def search_models(ctx: Context, query: str = "", limit: int = 20) -> list:
    """Text-generation models with safetensors weights on the Hugging Face hub, most downloaded first."""
    found = HfApi().list_models(search=query or None, pipeline_tag="text-generation", filter="safetensors",
                                sort="downloads", limit=limit, expand=["downloads", "safetensors", "gated"])
    out = []
    for m in found:
        params = getattr(m, "safetensors", None)
        out.append({"id": m.id, "downloads": m.downloads, "parameters": getattr(params, "total", None),
                    "gated": bool(getattr(m, "gated", False))})
    return out


def open_model(ctx: Context, model: str) -> dict:
    ctx.open_model(model)
    return describe_model(ctx)


TOOLS = {t.name: t for t in [
    Tool("describe_model", "Architecture of the open model: layers, heads, MLP width, naming, and whether it is loaded.", obj(), describe_model),
    Tool("list_tensors", "Weight tensors whose name matches a regular expression, with shapes.",
         obj(match=STR, limit=INT), list_tensors),
    Tool("edit_weights", "Change a block of a weight matrix in place: op 'scale' multiplies, 'set' assigns, 'add' adds `value`. "
         "Vectors (norm gains) are one row: rows [0, 1].",
         obj(["tensor", "rows", "cols", "op", "value"], tensor=STR, rows=SPAN, cols=SPAN,
             op={"enum": ["scale", "set", "add"]}, value=NUM), edit_weights),
    Tool("edit_neurons", "Scale (value 0 silences) or clamp the activations of MLP neurons of a layer on every forward pass.",
         obj(["layer", "neurons", "op", "value"], layer=INT, neurons=INTS, op={"enum": ["scale", "clamp"]}, value=NUM), edit_neurons),
    Tool("edit_heads", "Scale (value 0 silences) or clamp the outputs of attention heads of a layer, before the output projection.",
         obj(["layer", "heads", "op", "value"], layer=INT, heads=INTS, op={"enum": ["scale", "clamp"]}, value=NUM), edit_heads),
    Tool("skip_layers", "Skip whole layers: each passes its input straight on.", obj(["layers"], layers=INTS), skip_layers),
    Tool("undo", "Undo the last edits, most recent first.", obj(steps=INT), undo),
    Tool("list_edits", "The edits in force, oldest first.", obj(), list_edits),
    Tool("run", "Run a prompt: next-token probabilities before and after the edits, KL(before||after) in nats, and greedy "
         "continuations of both. Also records MLP activations for top_neurons and neuron_info.",
         obj(["prompt"], prompt=STR, tokens=INT), run),
    Tool("top_neurons", "The neurons of a layer that fired hardest at the last token of the latest run ('activation'), or "
         "that write the largest output ('down_norm').", obj(["layer"], layer=INT, k=INT, by={"enum": ["activation", "down_norm"]}), top_neurons),
    Tool("neuron_info", "One MLP neuron: tokens it promotes and suppresses (its output read through the unembedding), weight "
         "norms, and its activation at each token of the latest run.", obj(["layer", "neuron"], layer=INT, neuron=INT), neuron_info),
    Tool("export", "Save the edited model as a transformers folder under ~/loupe-exports.", obj(name=STR), export),
    Tool("search_models", "Search the Hugging Face hub for text-generation models.", obj(query=STR, limit=INT), search_models),
    Tool("open_model", "Open another model by hub id or local folder; drops all edits.", obj(["model"], model=STR), open_model),
]}


def signature(t: Tool) -> str:
    """`edit_neurons(layer: int, neurons: int[], op: scale|clamp, value: number)`; optional arguments end in `?`."""
    def kind(s: dict) -> str:
        if "enum" in s:
            return "|".join(s["enum"])
        return f"{kind(s['items'])}[]" if s.get("type") == "array" else {"integer": "int"}.get(s["type"], s["type"])
    req = set(t.schema["required"])
    args = [f"{k}{'' if k in req else '?'}: {kind(v)}" for k, v in t.schema["properties"].items()]
    return f"{t.name}({', '.join(args)})"


def guide(ctx: Context, url: str) -> str:
    """Instructions for an outside agent (Claude Code, Codex, ...) to operate this Loupe over HTTP with curl."""
    model = json.dumps(describe_model(ctx), separators=(",", ":"))
    tools = "\n".join(f"- `{signature(t)}`: {t.description}" for t in TOOLS.values())
    return f"""# Operating Loupe

Loupe is running at {url}. It holds an open-weights language model in memory and shows its weights to the user
as a map in their browser. You can inspect and edit the model; every edit appears on the user's map and in their
before/after panel as you make it. Edits are undoable, so try things.

## Calling a tool

    curl -s {url}/api/tools/NAME -H 'content-type: application/json' -d '{{"arg": 1}}'

The reply is the tool's result as JSON; errors come back as HTTP 400 with `{{"detail": "..."}}`. To make several
calls in one request, in order, stopping at the first error:

    curl -s {url}/api/batch -H 'content-type: application/json' -d '[{{"tool": "edit_neurons", "args": {{...}}}}, {{"tool": "run", "args": {{...}}}}]'

## Tools (`?` marks optional arguments)

{tools}

## The model now

{model}

## How to work

- A neuron is an MLP unit: neuron i of a layer is row i of gate_proj and up_proj and column i of down_proj.
  Single neurons are redundant; expect small effects (KL around 0.001) unless you edit many or strong ones.
- `run` a prompt before `top_neurons` or `neuron_info`: they read the activations of the latest run.
- Report what changed with the numbers from `run` (probabilities of the top tokens, KL, the continuations).
- Do not `open_model` or `export` unless the user asks: opening drops all edits, exporting writes to disk.
- The first `run` loads the model and can take half a minute.
"""


def call(ctx: Context, name: str, args: dict) -> Any:
    if name not in TOOLS:
        raise ValueError(f"no tool {name}")
    return TOOLS[name].run(ctx, **args)
