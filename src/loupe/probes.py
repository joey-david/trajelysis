"""Looks into a stepped answer after the fact, from what the stepper kept of each pass:

- `pass_diff` reruns the latest finished pass on the model as it is now and compares it with the record, so an
  edit made since shows as what it changed: each neuron and head, the stream after each layer, the output.
- `attention_grid` gives one head's attention over the whole conversation, token by token, as the model is now.
- `word_lens` gives the chance of a word at every layer of every pass: where in depth and in the answer it forms.
- `logit_lens` reads every layer of every pass through the unembedding: what the model would say if it stopped there.
- `attribution` splits the latest choice among the parts that wrote it (direct logit attribution): the embedding, each
  head, each MLP and its neurons, by what each added to the margin of the chosen token over the runner-up.
- `head_ablation` silences each head in turn and reruns the latest pass: how much the margin falls without it.
"""

from __future__ import annotations

import base64

import numpy as np
import torch

from loupe.concept import token_ids
from loupe.live import Live, as_linear

pack = lambda a: {"shape": list(a.shape), "data": base64.b64encode(np.asarray(a, np.float16).tobytes()).decode()}  # noqa: E731


def latest(entry: dict, key: str) -> dict[int, np.ndarray]:
    """A pass's per-index values by layer, the latest run of a repeated layer winning."""
    return {entry["order"][i]: v for i, v in sorted(entry[key].items())}


def pass_diff(live: Live, ids: torch.Tensor, history: list[dict], k: int = 10) -> dict:
    if not history:
        raise ValueError("No finished token yet: let the answer make one (step until 'token') first.")
    before = history[-1]
    heads = live.model.config.num_attention_heads
    after: dict[str, dict[int, np.ndarray]] = {"neurons": {}, "z": {}, "out": {}}
    live.wait()
    with live.lock, torch.no_grad():
        hooks = []
        def keep(key, i, pre):
            def hook(m, args, output=None):
                x = (args[0] if pre else output[0] if isinstance(output, tuple) else output)[0, -1]
                after[key][i] = x.float().cpu().numpy()
            return hook
        for i, layer in enumerate(live.layers):
            if "down" in layer:
                hooks.append(live.module(layer["down"]).register_forward_pre_hook(keep("neurons", i, True)))
            if "o" in layer:
                hooks.append(live.module(layer["o"]).register_forward_pre_hook(keep("z", i, True)))
            hooks.append(live.blocks[i].register_forward_hook(keep("out", i, False)))
        try:
            logits = live.model(ids[: before["length"]][None].to(live.device), use_cache=False).logits[0, -1].float()
        finally:
            for h in hooks:
                h.remove()
    lp_b, lp_a = before["logprobs"].float(), torch.log_softmax(logits.cpu(), -1)
    kl = float((lp_b.exp() * (lp_b - lp_a)).sum())
    tok = live.tokenizer
    top = lambda lp: [[tok.decode([int(j)]), float(v)] for v, j in zip(*lp.exp().topk(5))]  # noqa: E731
    neurons_b, z_b, out_b = latest(before, "neurons"), latest(before, "z"), latest(before, "out")
    neurons = {i: np.abs(after["neurons"][i] - v) for i, v in neurons_b.items() if i in after["neurons"]}
    per_head = {i: np.linalg.norm((after["z"][i] - v).reshape(heads, -1), axis=-1) for i, v in z_b.items() if i in after["z"]}
    stream = [{"layer": i, "change": float(np.linalg.norm(after["out"][i] - v) / (np.linalg.norm(v) + 1e-9))}
              for i, v in sorted(out_b.items()) if i in after["out"]]
    # Rerunning without the cache the pass used shifts the stream by rounding alone, so a change counts from 3% of
    # the stream (or a tenth of the largest change).
    floor = max(0.03, 0.1 * max((x["change"] for x in stream), default=0))
    first = next((x["layer"] for x in stream if x["change"] > floor), None)
    flat = sorted(((float(d[n]), i, int(n)) for i, d in neurons.items() for n in np.argsort(-d)[:k]), reverse=True)[:k]
    return {
        "reads": tok.decode([int(ids[before["length"] - 1])]), "chose": tok.decode([before["chosen"]]),
        "before": top(lp_b), "after": top(lp_a), "kl": round(kl, 5), "stream": stream, "first_changed_layer": first,
        "neurons": [{"layer": i, "neuron": n, "before": float(neurons_b[i][n]), "after": float(after["neurons"][i][n])} for _, i, n in flat],
        "heads": sorted(({"layer": i, "head": int(h), "change": float(d[h])} for i, d in per_head.items() for h in np.argsort(-d)[:3]),
                        key=lambda x: -x["change"])[:k],
    }


def attention_grid(live: Live, ids: torch.Tensor, layer: int, head: int, last: int = 256) -> dict:
    """Head `head` of layer `layer` over the conversation (its last `last` tokens shown), rows the reading token."""
    if not 0 <= layer < len(live.layers) or "attention" not in live.layers[layer]:
        raise ValueError(f"layer must lie in 0..{len(live.layers) - 1}")
    if not 0 <= head < live.model.config.num_attention_heads:
        raise ValueError(f"head must lie in 0..{live.model.config.num_attention_heads - 1}")
    if len(ids) == 0:
        raise ValueError("no conversation yet")
    got: dict = {}
    live.wait()
    with live.lock, torch.no_grad():
        mode = live.model.config._attn_implementation
        live.model.set_attn_implementation("eager")  # the fused kernels don't hand back attention weights
        def hook(m, args, output):
            got["w"] = output[1][0, head, -last:, -last:].float().cpu().numpy()
        h = live.module(live.layers[layer]["attention"]).register_forward_hook(hook)
        try:
            live.model(ids[None].to(live.device), use_cache=False)
        finally:
            h.remove()
            live.model.set_attn_implementation(mode)
    shown = ids[-last:]
    return {"layer": layer, "head": head, "offset": len(ids) - len(shown),
            "tokens": [live.tokenizer.decode([int(t)]) for t in shown], "weights": pack(got["w"])}


def lens_points(live: Live, history: list[dict], read):
    """Every pass's stream after the embedding and after each layer, read through the final norm and the
    unembedding into chances, then by `read` (chances [points, vocab], the pass's entry -> one value per point).
    The grid of values, rows the embedding and then the layers of the latest pass's order, columns the passes."""
    if not history:
        raise ValueError("No finished token yet: let the answer make one first.")
    rows = [("embedding", -1)] + [("layer", i) for i in range(len(history[-1]["order"]))]
    grid: list[list] = [[None] * len(history) for _ in rows]
    live.wait()
    with live.lock, torch.no_grad():
        unembed = live.model.get_output_embeddings()
        norm = live.module(live.final_norm) if live.final_norm else (lambda x: x)
        for c, entry in enumerate(history):
            if entry["points"] is None:
                continue
            values = read(torch.softmax(unembed(norm(entry["points"].to(live.device, unembed.weight.dtype))).float(), -1), entry)
            at = {kind: j for j, kind in enumerate(entry["kinds"])}
            for r, kind in enumerate(rows):
                if kind in at:
                    grid[r][c] = values[at[kind]]
    return grid


def columns(live: Live, ids: torch.Tensor, history: list[dict]) -> dict:
    """Names for a lens grid's rows and columns: the layers, and for each pass the token read and the one made."""
    return {
        "rows": ["embedding"] + [f"layer {i}" for i in history[-1]["order"]],
        "columns": [{"reads": live.tokenizer.decode([int(ids[e["length"] - 1])]), "made": live.tokenizer.decode([e["chosen"]])} for e in history],
    }


def word_lens(live: Live, ids: torch.Tensor, history: list[dict], text: str) -> dict:
    """The chance of `text` (its tokens' chances summed) read off the stream after the embedding and after each
    layer, for every pass of the answer."""
    word, tokens = token_ids(live, text)
    grid = lens_points(live, history, lambda p, entry: [round(float(v), 5) for v in p[:, word].sum(-1)])
    return {"tokens": tokens, **columns(live, ids, history), "p": grid}


def logit_lens(live: Live, ids: torch.Tensor, history: list[dict]) -> dict:
    """At every layer of every pass, the model's top guess read off the stream (`top`: token, chance) and the
    chance it gives the token the pass finally chose (`chosen`): where in depth each word of the answer forms."""
    tok = live.tokenizer

    def read(p, entry):
        best = p.max(-1)
        return [[tok.decode([int(j)]), round(float(v), 4), round(float(c), 4)]
                for v, j, c in zip(best.values, best.indices, p[:, entry["chosen"]])]

    return {**columns(live, ids, history), "cells": lens_points(live, history, read)}


def margin(live: Live, entry: dict) -> tuple[int, int]:
    """The token a pass chose and its runner-up, from the pass's own output."""
    best = entry["logprobs"].float().topk(2).indices.tolist()
    chosen = entry["chosen"]
    return chosen, best[1] if best[0] == chosen else best[0]


def attribution(live: Live, ids: torch.Tensor, history: list[dict], k: int = 12) -> dict:
    """Direct logit attribution for the latest pass: what each part wrote into the stream at the last position,
    read through the final norm (its scale frozen at this pass's value, as is usual) and the unembedding, against
    the margin of the chosen token over the runner-up. The parts' shares add up to the margin, but for biases."""
    if not history:
        raise ValueError("No finished token yet: let the answer make one first.")
    entry = history[-1]
    chosen, rival = margin(live, entry)
    heads = live.model.config.num_attention_heads
    live.wait()
    with live.lock, torch.no_grad():
        table = live.model.get_output_embeddings().weight
        d = (table[chosen] - table[rival]).float().cpu()
        x = torch.from_numpy(entry["out"][max(entry["out"])]).float()  # the stream after the last layer
        if live.final_norm:
            norm = live.module(live.final_norm)
            y = norm(x.to(live.device, table.dtype)[None])[0].float().cpu()
            bias = getattr(norm, "bias", None)
            centred = bias is not None  # a LayerNorm takes the mean out too
            if centred:
                y, x = y - bias.float().cpu(), x - x.mean()
            gain = torch.where(x.abs() > 1e-6, y / x, torch.zeros_like(x))  # the frozen norm, as a gain per channel
            u = gain * d
            if centred:
                u = u - u.mean()  # (v - mean v) . u  ==  v . (u - mean u)
        else:
            u = d
        neurons, per_head, layers = {}, {}, []
        z, acts = latest(entry, "z"), latest(entry, "neurons")
        for i, layer in enumerate(live.layers):
            row = {"layer": i, "attention": None, "mlp": None}
            if i in z and "o" in layer:
                v = as_linear(live.module(layer["o"])).float().cpu().T @ u
                per_head[i] = (torch.from_numpy(z[i]) * v).view(heads, -1).sum(-1).numpy()
                row["attention"] = round(float(per_head[i].sum()), 4)
            if i in acts and "down" in layer:
                neurons[i] = acts[i] * (as_linear(live.module(layer["down"])).float().cpu().T @ u).numpy()
                row["mlp"] = round(float(neurons[i].sum()), 4)
            if row["attention"] is not None or row["mlp"] is not None:
                layers.append(row)
        kinds = {kind: j for j, kind in enumerate(entry["kinds"])}
        embedding = float(entry["points"][kinds[("embedding", -1)]].float() @ u) if ("embedding", -1) in kinds else 0.0
    lp = entry["logprobs"].float()
    top = lambda scores, name: sorted(  # noqa: E731
        ({"layer": i, name: int(j), "score": round(float(s[j]), 4)} for i, s in scores.items() for j in np.argsort(-np.abs(s))[:k]),
        key=lambda x: -abs(x["score"]))[:k]
    tok = live.tokenizer
    return {
        "chosen": tok.decode([chosen]), "rival": tok.decode([rival]), "margin": round(float(lp[chosen] - lp[rival]), 4),
        "explained": round(embedding + sum(float(v.sum()) for v in per_head.values()) + sum(float(v.sum()) for v in neurons.values()), 4),
        "embedding": round(embedding, 4), "layers": layers, "heads": top(per_head, "head"), "neurons": top(neurons, "neuron"),
        "map": {"neurons": {i: pack(v) for i, v in neurons.items()}, "heads": {i: pack(v) for i, v in per_head.items()}},
    }


def head_ablation(live: Live, ids: torch.Tensor, history: list[dict], k: int = 12) -> dict:
    """Zero-ablate every attention head in turn (its input to the output projection, at every position) and rerun
    the latest pass on the model as it is now: how much the margin of the chosen token over the runner-up falls
    without it. One batched run per layer: copy h of the input has head h silenced, the last copy none."""
    if not history:
        raise ValueError("No finished token yet: let the answer make one first.")
    entry = history[-1]
    chosen, rival = margin(live, entry)
    heads = live.model.config.num_attention_heads
    x = ids[: entry["length"]][None].repeat(heads + 1, 1)
    effect = np.full((len(live.layers), heads), np.nan)
    live.wait()
    with live.lock, torch.no_grad():
        x = x.to(live.device)
        silence = torch.arange(heads, device=live.device)

        def hook(m, args):
            z = args[0].clone()
            b, t, _ = z.shape
            z.view(b, t, heads, -1)[silence, :, silence] = 0  # copy h, every position, head h
            return (z, *args[1:])

        base = None
        for i, layer in enumerate(live.layers):
            if "o" not in layer:
                continue
            h = live.module(layer["o"]).register_forward_pre_hook(hook)
            try:
                logits = live.model(x, use_cache=False, logits_to_keep=1).logits[:, -1].float()
            finally:
                h.remove()
            gap = (logits[:, chosen] - logits[:, rival]).cpu().numpy()
            base = float(gap[-1])
            effect[i] = gap[-1] - gap[:-1]
    tok = live.tokenizer
    order = np.argsort(-np.nan_to_num(np.abs(effect)), axis=None)[:k]
    return {
        "chosen": tok.decode([chosen]), "rival": tok.decode([rival]), "margin": None if base is None else round(base, 4),
        "effect": [[None if np.isnan(v) else round(float(v), 4) for v in row] for row in effect],
        "top": [{"layer": int(i), "head": int(j), "drop": round(float(effect[i, j]), 4)} for i, j in zip(*np.unravel_index(order, effect.shape))],
    }
