"""Which MLP neurons and attention heads are tied to a token or word: the ones whose output pushes the model
towards saying it. A unit's push is its output read through the unembedding (direct logit attribution): for a
neuron, its column of down_proj against the token's unembedding row (as a cosine); for a head, its block of
o_proj. That is what the weights can write. Scaled by what each unit actually did at each pass of the latest answer, it is what
they wrote in that answer. The final norm's scale is ignored; its gain is kept."""

from __future__ import annotations

import base64

import numpy as np
import torch

from loupe.live import Live


def token_ids(live: Live, text: str) -> tuple[list[int], list[str]]:
    """A word's first token, with and without a leading space (" Paris" and "Paris" are different tokens)."""
    tok = live.tokenizer
    ids = sorted({ids[0] for t in {text.strip(), " " + text.strip()} if (ids := tok(t, add_special_tokens=False)["input_ids"])})
    if not ids:
        raise ValueError("no token in that text")
    return ids, [tok.decode([i]) for i in ids]


def directions(live: Live, text: str) -> tuple[torch.Tensor, list[str]]:
    """The unembedding direction of a word: the mean of the rows of its tokens (see token_ids), less the mean row,
    times the final norm's gain."""
    ids, tokens = token_ids(live, text)
    table = live.model.get_output_embeddings().weight
    u = table[ids].float().mean(0) - table.float().mean(0)  # less what every token shares, which says nothing of this one
    norm = live.module(live.final_norm) if live.final_norm else None
    if norm is not None and getattr(norm, "weight", None) is not None:
        u = u * norm.weight.float()
    return u, tokens


def lookup(live: Live, history: list[dict], text: str, source: str = "weights", k: int = 20) -> dict:
    """Top neurons and heads for `text`, by what they can write ('weights') or wrote in the latest answer
    ('answer'), with every layer's scores for the map. Scores are signed: positive pushes towards the text."""
    if source not in ("weights", "answer"):
        raise ValueError("source must be 'weights' or 'answer'")
    if source == "answer" and not history:
        raise ValueError("No answer yet: talk to the model and let it make at least one token (start_answer, step).")
    live.wait()
    heads = live.model.config.num_attention_heads
    with live.lock, torch.no_grad():
        u, tokens = directions(live, text)
        neurons: dict[int, np.ndarray] = {}
        per_head: dict[int, np.ndarray] = {}
        for i, layer in enumerate(live.layers):
            if "down" in layer:  # each neuron's push: its output column against u
                down = live.linear(layer["down"]).float()
                w = (down.T @ u.to(live.device)).cpu().numpy()
                if source == "weights":  # how closely it points at u, so big columns don't win by size alone
                    w = w / (down.norm(dim=0).cpu().numpy() * float(u.norm()) + 1e-12)
                else:
                    w = w * sum((p["neurons"][j] for p in history for j, l in enumerate(p["order"]) if l == i and j in p["neurons"]),
                                np.zeros_like(w))
                neurons[i] = w
            if "o" in layer:  # each head's output block against u: a vector per head
                o = live.linear(layer["o"]).float()
                v = (o.T @ u.to(live.device)).view(heads, -1).cpu().numpy()
                if source == "answer":
                    z = [p["z"][j] for p in history for j, l in enumerate(p["order"]) if l == i and j in p["z"]]
                    per_head[i] = sum(((zz.reshape(heads, -1) * v).sum(-1) for zz in z), np.zeros(heads))
                else:
                    # How much of the head's output room lies along u (1 if all of it could).
                    size = o.view(o.shape[0], heads, -1).norm(dim=(0, 2)).cpu().numpy() / np.sqrt(v.shape[1])
                    per_head[i] = np.linalg.norm(v, axis=-1) / (size * float(u.norm()) + 1e-12)
    def top(scores: dict[int, np.ndarray], unit: str) -> list[dict]:
        flat = [(float(v[n]), layer, int(n)) for layer, v in scores.items() for n in np.argsort(-v)[:k]]
        return [{"layer": layer, unit: n, "score": round(s, 4)} for s, layer, n in sorted(flat, reverse=True)[:k]]
    pack = lambda a: {"shape": list(a.shape), "data": base64.b64encode(a.astype(np.float16).tobytes()).decode()}  # noqa: E731
    return {
        "tokens": tokens, "source": source,
        "neurons": top(neurons, "neuron"), "heads": top(per_head, "head"),
        "map": {"neurons": {i: pack(np.clip(v, 0, None)) for i, v in neurons.items()},
                "heads": {i: pack(np.clip(v, 0, None)) for i, v in per_head.items()}},
    }
