"""What an agent (or the page's own buttons) can do to the open model, as named tools with JSON schemas.

The same registry backs the page's buttons, the HTTP API that outside agents call (described to them by `guide`)
and the MCP server, so every client sees the same operations and every edit goes through the session, which
keeps the map in step with the model.
"""

from __future__ import annotations

import base64
import itertools
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
from huggingface_hub import HfApi

from loupe.concept import lookup
from loupe.probes import attention_grid, attribution, head_ablation, logit_lens, pass_diff, word_lens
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
        "layers": len(s.layers), "hidden_size": c.get("hidden_size"), "mlp_neurons_per_layer": s.neurons,
        "attention_heads": c.get("num_attention_heads"), "kv_heads": c.get("num_key_value_heads"), "head_dim": s.head_dim,
        "vocab_size": c.get("vocab_size"), "tied_embeddings": c.get("tie_word_embeddings"),
        "layer_modules_example": first, "live": s.live.status(),
        "notes": "layer_modules_example names each layer's projections by role (q k v or fused qkv, o, gate up or "
                 "fused gate_up, down). MLP neuron i is output i of gate and up and input i of down; head h is outputs "
                 "h*head_dim..(h+1)*head_dim of q and the same inputs of o. Checkpoint tensors keep their stored layout: "
                 "nn.Linear weights are [out, in], GPT-2's Conv1D weights [in, out].",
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
    module = s.layer(layer, "down")
    out = []
    for a, b in runs(neurons):
        name = f"neuron {a}" if b == a + 1 else f"neurons {a}–{b - 1}"
        verb = "zero" if op == "scale" and value == 0 else f"{op} {value:g}"
        out.append(s.live.edit_activation(module, (a, b), op, value, f"{verb} layer {layer} {name}").public())
    return out


def edit_heads(ctx: Context, layer: int, heads: list[int], op: str, value: float) -> list:
    s = ctx.session
    module = s.layer(layer, "o")
    out = []
    for a, b in runs(heads):
        name = f"head {a}" if b == a + 1 else f"heads {a}–{b - 1}"
        verb = "zero" if op == "scale" and value == 0 else f"{op} {value:g}"
        out.append(s.live.edit_activation(module, (a * s.head_dim, b * s.head_dim), op, value, f"{verb} layer {layer} {name}").public())
    return out


def skip_layers(ctx: Context, layers: list[int]) -> dict:
    s = ctx.session
    s.live.wait()
    gone = sorted(set(layers))
    for i in gone:
        s.layer(i)
    order = [i for i in s.live.pending or s.live.order if i not in gone]
    name = f"layer {gone[0]}" if len(gone) == 1 else f"layers {', '.join(map(str, gone))}"
    return s.live.set_order(order, f"skip {name}").public()


def set_layer_order(ctx: Context, order: list[int]) -> dict:
    """Run the original layers in any order: leave some out, repeat or swap them."""
    return ctx.session.live.set_order(order, f"layer order {' '.join(map(str, order))}").public()


def merge_kv_heads(ctx: Context, groups: int, layers: list[int] | None = None) -> list:
    """Average each layer's key and value heads in groups, so `groups` distinct kv heads remain (1 is multi-query
    attention). Each head keeps its slot, so the model's shape is unchanged."""
    s = ctx.session
    out = []
    for i in layers if layers is not None else range(len(s.layers)):
        layer = s.layer(i)
        if "k" not in layer or "v" not in layer:
            raise ValueError(f"layer {i} has no separate k and v projections")
        for role in ("k", "v"):
            tensor = s.tensor_of(layer[role])
            s.live.wait()
            w = s.live.matrix(tensor)  # [out, in]: separate k and v projections are nn.Linear
            heads = w.shape[0] // s.head_dim
            if groups < 1 or heads % groups:
                raise ValueError(f"groups must divide the {heads} kv heads")
            h = w.float().view(groups, heads // groups, s.head_dim, -1)
            merged = h.mean(1, keepdim=True).expand_as(h).reshape(w.shape)
            out.append(s.edit_weights(tensor, [0, w.shape[0]], [0, w.shape[1]], "replace", merged,
                                      f"merge layer {i} {role} heads into {groups}").public())
    return out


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
    down = s.layer(layer, "down")
    if by == "activation":
        acts = s.live.activations()
        if not acts:
            raise ValueError("no run yet: call run first")
        if down not in acts["layers"]:
            raise ValueError(f"layer {layer} did not run in the latest run")
        v = acts["values"][acts["layers"].index(down)].numpy()
    elif by == "down_norm":
        s.live.wait()
        v = s.live.linear(down).float().norm(dim=0).cpu().numpy()
    else:
        raise ValueError("by must be 'activation' or 'down_norm'")
    order = np.argsort(-np.abs(v))[:k]
    return [{"neuron": int(i), by: float(v[i])} for i in order]


def neuron_info(ctx: Context, layer: int, neuron: int) -> dict:
    s = ctx.session
    s.layer(layer, "down")
    return {"layer": layer, "neuron": neuron, **s.live.neuron(s.layer(layer), neuron)}


def lookup_concept(ctx: Context, text: str, source: str = "weights", k: int = 20) -> dict:
    out = lookup(ctx.session.live, ctx.session.stepper.history, text, source, k)
    out.pop("map")  # for the page only
    return out


def compare_pass(ctx: Context) -> dict:
    s = ctx.session
    return pass_diff(s.live, s.stepper.ids, s.stepper.history)


def attention_pattern(ctx: Context, layer: int, head: int, k: int = 5) -> dict:
    """For each of the latest tokens, the earlier tokens one head reads most."""
    s = ctx.session
    g = attention_grid(s.live, s.stepper.ids, layer, head, last=16)
    n = len(g["tokens"])
    w = np.frombuffer(base64.b64decode(g["weights"]["data"]), np.float16).reshape(n, n)
    return {"layer": layer, "head": head, "reads": [
        {"token": g["tokens"][q], "top": [[g["tokens"][j], round(float(w[q, j]), 3)] for j in np.argsort(-w[q, : q + 1])[:k]]} for q in range(n)]}


def lens_of_word(ctx: Context, text: str) -> dict:
    s = ctx.session
    return word_lens(s.live, s.stepper.ids, s.stepper.history, text)


def lens_of_answer(ctx: Context) -> dict:
    s = ctx.session
    return logit_lens(s.live, s.stepper.ids, s.stepper.history)


def attribute(ctx: Context, k: int = 12) -> dict:
    s = ctx.session
    out = attribution(s.live, s.stepper.ids, s.stepper.history, k)
    out.pop("map")  # for the page only
    return out


def ablate_heads(ctx: Context, k: int = 12) -> dict:
    s = ctx.session
    return head_ablation(s.live, s.stepper.ids, s.stepper.history, k)


def export(ctx: Context, name: str = "") -> dict:
    s = ctx.session
    stem = name or f"{s.ref.split('/')[-1]}-edited"
    folder = EXPORTS / stem
    n = 1
    while folder.exists():
        n += 1
        folder = EXPORTS / f"{stem}-{n}"
    return {"folder": str(s.live.export(folder))}


def summary(ctx: Context, state: dict) -> dict:
    """What an agent needs from the stepper's state: where it is paused, the answer so far, what it would say."""
    s = ctx.session.stepper
    e, r = state["event"], state["record"]
    where = {"embedding": "before layer 0", "heads": "layer {}: heads computed, before the output projection",
             "attention": "layer {}: after attention", "neurons": "layer {}: neurons computed, before the down projection",
             "layer": "after layer {}", "token": "pass done", "done": "answer finished"}[e["kind"]].format(e["layer"])
    lens = next((x for x in reversed(r["lens"]) if x["top"]), None) if r else None
    return {"paused_at": where, "event": e, "pass": state["pass"],
            "answer_so_far": ctx.session.live.tokenizer.decode(s.ids[s.prompt:], skip_special_tokens=True),
            "would_say_now": [t[:2] for t in lens["top"]] if lens else None, "chosen_token": r.get("token") if r else None}


def start_answer(ctx: Context, messages: list[dict], tokens: int = 64, template: bool = True) -> dict:
    return summary(ctx, ctx.session.stepper.start(messages, max(1, min(tokens, 512)), template))


def step(ctx: Context, until: str = "op", to: dict | None = None) -> dict:
    return summary(ctx, ctx.session.stepper.step(until, to))


def poke(ctx: Context, units: list[int], op: str, value: float) -> dict:
    return summary(ctx, ctx.session.stepper.poke(units, op, value))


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
    Tool("set_layer_order", "Run the model's original layers in this order, e.g. [0, 1, 1, 2, 3] repeats layer 1 and "
         "[0, 2, 1, 3] swaps two. Replaces any earlier skip or order.", obj(["order"], order=INTS), set_layer_order),
    Tool("merge_kv_heads", "Average key and value heads in groups so `groups` distinct kv heads remain per layer (1 makes "
         "multi-query attention); all layers unless `layers` is given.", obj(["groups"], groups=INT, layers=INTS), merge_kv_heads),
    Tool("undo", "Undo the last edits, most recent first.", obj(steps=INT), undo),
    Tool("list_edits", "The edits in force, oldest first.", obj(), list_edits),
    Tool("run", "Run a prompt: next-token probabilities before and after the edits, KL(before||after) in nats, and greedy "
         "continuations of both. Also records MLP activations for top_neurons and neuron_info.",
         obj(["prompt"], prompt=STR, tokens=INT), run),
    Tool("top_neurons", "The neurons of a layer that fired hardest at the last token of the latest run ('activation'), or "
         "that write the largest output ('down_norm').", obj(["layer"], layer=INT, k=INT, by={"enum": ["activation", "down_norm"]}), top_neurons),
    Tool("neuron_info", "One MLP neuron: tokens it promotes and suppresses (its output read through the unembedding), weight "
         "norms, and its activation at each token of the latest run.", obj(["layer", "neuron"], layer=INT, neuron=INT), neuron_info),
    Tool("start_answer", "Start answering a conversation ([{role, content}], formatted by the model's chat template unless "
         "template is false) one step at a time; pauses before layer 0 of the first pass. The user watches it on the map.",
         obj(["messages"], messages={"type": "array", "items": {"type": "object"}}, tokens=INT, template={"type": "boolean"}), start_answer),
    Tool("step", "Run the answer on to the next stop: 'op' (heads computed, after attention, neurons computed, after the "
         "layer), 'sublayer', 'layer', 'token' (one whole pass) or 'answer' (to the end); or with `to` "
         "({index, kind}: a layer's running index and a stop kind) to that point of the current pass. Edits made "
         "while paused act on what runs next.",
         obj(until={"enum": ["op", "sublayer", "layer", "token", "answer"]},
             to={"type": "object", "properties": {"index": INT, "kind": {"enum": ["heads", "attention", "neurons", "layer"]}}}), step),
    Tool("poke", "While paused at heads or neurons, scale or set some of them for this pass only (units are head or "
         "neuron indices).", obj(["units", "op", "value"], units=INTS, op={"enum": ["scale", "set"]}, value=NUM), poke),
    Tool("lookup_concept", "The MLP neurons and attention heads most tied to a token or word: by what their output can "
         "write towards it through the unembedding ('weights'), or by what they wrote towards it over the latest stepped "
         "answer ('answer'). Signed scores; positive pushes the model to say it.",
         obj(["text"], text=STR, source={"enum": ["weights", "answer"]}, k=INT), lookup_concept),
    Tool("compare_pass", "Rerun the latest finished pass of the stepped answer on the model as it is now (after any "
         "edits since) and compare it with the record: the output before and after, KL(before||after), how much the "
         "stream changed after each layer, the first layer that changed, and the neurons and heads that changed most.",
         obj(), compare_pass),
    Tool("attention_pattern", "For the latest tokens of the conversation, which earlier tokens one attention head reads "
         "most, as the model is now.", obj(["layer", "head"], layer=INT, head=INT, k=INT), attention_pattern),
    Tool("word_lens", "The chance of a word read off the stream after the embedding and after each layer, for every "
         "pass of the stepped answer: where in depth and in the answer the model comes to say it.",
         obj(["text"], text=STR), lens_of_word),
    Tool("logit_lens", "Every layer of every pass of the stepped answer read through the final norm and unembedding: "
         "the top guess and its chance, and the chance of the token the pass finally chose. Rows: embedding, then layers.",
         obj(), lens_of_answer),
    Tool("attribution", "Direct logit attribution for the latest pass: how much the embedding, each layer's attention "
         "and MLP, and the top heads and neurons added to the logit margin of the chosen token over the runner-up "
         "(final norm scale frozen).", obj(k=INT), attribute),
    Tool("head_ablation", "Zero-ablate each attention head in turn and rerun the latest pass: how much the logit margin "
         "of the chosen token over the runner-up falls without it (positive: the head helped). A grid layers x heads "
         "and the top heads.", obj(k=INT), ablate_heads),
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

- A neuron is an MLP unit: output i of the layer's gate and up projections and input i of its down projection
  (`describe_model` names them for this model). Single neurons are redundant; expect small effects (KL around
  0.001) unless you edit many or strong ones.
- `run` a prompt before `top_neurons` or `neuron_info`: they read the activations of the latest run. Each run also
  lights the neurons and heads that fired on the user's map, so run the prompt you are studying.
- Layer edits (`skip_layers`, `set_layer_order`) replace one another; the latest order is the one in force.
- In a mixture of experts, the experts are view-only; attention, norms and layers can be edited.
- `start_answer` and `step` answer a conversation one step at a time while the user watches it move through the
  map. While it is paused, any edit acts on what runs next; `poke` changes the paused pass only. Use them when
  the user wants to see or steer how an answer forms; `run` is quicker for before/after comparisons.
- Report what changed with the numbers from `run` (probabilities of the top tokens, KL, the continuations).
- Do not `open_model` or `export` unless the user asks: opening drops all edits, exporting writes to disk.
- The first `run` loads the model and can take half a minute.
"""


# The tools that change the model; a session file keeps their calls, and opening it replays them.
EDITING = {"edit_weights", "edit_neurons", "edit_heads", "skip_layers", "set_layer_order", "merge_kv_heads", "undo"}


def call(ctx: Context, name: str, args: dict) -> Any:
    if name not in TOOLS:
        raise ValueError(f"no tool {name}")
    out = TOOLS[name].run(ctx, **args)
    if name in EDITING:
        ctx.session.log.append({"tool": name, "args": args})
    return out


def save_session(ctx: Context) -> dict:
    """What a session file holds besides the conversation, which the page adds: the model and its edits."""
    s = ctx.session
    return {"loupe": 1, "model": s.ref, "revision": s.source.revision, "edits": list(s.log)}  # a copy: later calls append


def open_session(ctx: Context, saved: dict) -> dict:
    """Open a session file's model (if another is open) with no edits, then replay its edits."""
    if saved.get("loupe") != 1 or not isinstance(saved.get("edits"), list):
        raise ValueError("not a Loupe session file")
    if saved["model"] != ctx.session.ref:
        ctx.open_model(saved["model"])
    elif ctx.session.live.edits:
        call(ctx, "undo", {"steps": len(ctx.session.live.edits)})
    ctx.session.log = []
    for c in saved["edits"]:
        call(ctx, c["tool"], c["args"])
    return save_session(ctx)
