"""Looks into a stepped answer after the fact, from what the stepper kept of each pass:

- `pass_diff` reruns the latest finished pass on the model as it is now and compares it with the record, so an
  edit made since shows as what it changed: each neuron and head, the stream after each layer, the output.
- `attention_grid` gives one head's attention over the whole conversation, token by token, as the model is now.
- `word_lens` gives the chance of a word at every layer of every pass: where in depth and in the answer it forms.
"""

from __future__ import annotations

import base64

import numpy as np
import torch

from loupe.concept import token_ids
from loupe.live import Live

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
        "map": {"neurons": {i: pack(v) for i, v in neurons.items()}, "heads": {i: pack(v) for i, v in per_head.items()}},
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


def word_lens(live: Live, ids: torch.Tensor, history: list[dict], text: str) -> dict:
    """The chance of `text` (its tokens' chances summed) read off the stream after the embedding and after each
    layer, for every pass of the answer."""
    if not history:
        raise ValueError("No finished token yet: let the answer make one first.")
    word, tokens = token_ids(live, text)
    rows = [("embedding", -1)] + [("layer", i) for i in range(len(history[-1]["order"]))]
    grid = np.full((len(rows), len(history)), np.nan)
    live.wait()
    with live.lock, torch.no_grad():
        unembed = live.model.get_output_embeddings()
        norm = live.module(live.final_norm) if live.final_norm else (lambda x: x)
        for c, entry in enumerate(history):
            if entry["points"] is None:
                continue
            p = torch.softmax(unembed(norm(entry["points"].to(live.device, unembed.weight.dtype))).float(), -1)[:, word].sum(-1).cpu().numpy()
            at = {kind: j for j, kind in enumerate(entry["kinds"])}
            for r, kind in enumerate(rows):
                if kind in at:
                    grid[r, c] = p[at[kind]]
    order = history[-1]["order"]
    return {
        "tokens": tokens, "rows": ["embedding"] + [f"layer {l}" for l in order],
        "columns": [{"reads": live.tokenizer.decode([int(ids[e["length"] - 1])]), "made": live.tokenizer.decode([e["chosen"]])} for e in history],
        "p": [[None if np.isnan(v) else round(float(v), 5) for v in row] for row in grid],
    }
