"""A model's structure without its weights: the module tree, each module's tensors, and what their rows mean.

The model is built on the meta device from its config, so any architecture transformers knows gives its exact
module tree at no memory cost; tensor shapes and dtypes come from the checkpoint's safetensors headers.
"""

from __future__ import annotations

import torch
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM

from loupe.source import Source

CONFIG_KEYS = ("model_type", "hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
               "num_key_value_heads", "head_dim", "vocab_size", "max_position_embeddings", "tie_word_embeddings",
               "rope_theta", "sliding_window", "rms_norm_eps")


def kind_of(name: str, module: nn.Module, parent: nn.Module | None) -> str:
    cls = type(module).__name__
    if isinstance(module, nn.Embedding):
        return "embedding"
    if "Norm" in cls:
        return "norm"
    if isinstance(module, nn.Linear) or cls == "Conv1D":
        return "lm_head" if name == "lm_head" else "linear"
    if isinstance(module, nn.ModuleList):
        return "stack"
    if isinstance(parent, nn.ModuleList) and name.isdigit():
        return "block"
    if "Attention" in cls:
        return "attention"
    if "MLP" in cls or name in ("mlp", "feed_forward", "ffn"):
        return "mlp"
    return "module"


def groups(path: str, config) -> dict | None:
    """Which rows or columns of a matrix belong to one attention head or one MLP neuron."""
    leaf = path.rsplit(".", 1)[-1]
    heads = getattr(config, "num_attention_heads", None)
    kv = getattr(config, "num_key_value_heads", None) or heads
    head_dim = getattr(config, "head_dim", None) or (config.hidden_size // heads if heads else None)
    if leaf == "q_proj" and heads:
        return {"axis": 0, "size": head_dim, "count": heads, "label": "head"}
    if leaf in ("k_proj", "v_proj") and kv:
        return {"axis": 0, "size": head_dim, "count": kv, "label": "kv head"}
    if leaf == "o_proj" and heads:
        return {"axis": 1, "size": head_dim, "count": heads, "label": "head"}
    if leaf in ("gate_proj", "up_proj"):
        return {"axis": 0, "size": 1, "count": config.intermediate_size, "label": "neuron"}
    if leaf == "down_proj":
        return {"axis": 1, "size": 1, "count": config.intermediate_size, "label": "neuron"}
    return None


def checkpoint_name(param: str, available: dict, prefix: str) -> str | None:
    """The checkpoint's name for a parameter: some checkpoints drop or add the base model's prefix."""
    for candidate in (param, param.split(".", 1)[-1], f"{prefix}.{param}"):
        if candidate in available:
            return candidate
    return None


def load_structure(source: Source) -> dict:
    config = AutoConfig.from_pretrained(source.path("config.json").rsplit("/", 1)[0])
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config)
    available = source.tensors
    prefix = getattr(model, "base_model_prefix", "model")
    tensors: dict[str, dict] = {}
    tied: dict[str, str] = {}
    seen: dict[int, str] = {}  # parameter identity -> checkpoint name, to spot tied weights

    def node(path: str, name: str, module: nn.Module, parent: nn.Module | None) -> dict | None:
        own = []
        for pname, p in module.named_parameters(recurse=False):
            full = f"{path}.{pname}" if path else pname
            if id(p) in seen:  # a tied copy, such as lm_head sharing the embedding table
                tied[full] = ckpt = seen[id(p)]
            else:
                ckpt = checkpoint_name(full, available, prefix)
            if ckpt is None:
                continue
            seen.setdefault(id(p), ckpt)
            if ckpt not in tensors:
                info = available[ckpt]
                tensors[ckpt] = {"shape": list(info.shape), "dtype": info.dtype, "params": info.size}
            own.append({"role": pname, "tensor": ckpt, "tied": full in tied})
        children = [c for cname, child in module.named_children()
                    if (c := node(f"{path}.{cname}" if path else cname, cname, child, module))]
        params = sum(tensors[t["tensor"]]["params"] for t in own if not t["tied"]) + sum(c["params"] for c in children)
        if not own and not children:
            return None
        out = {"path": path, "name": name or type(module).__name__, "kind": kind_of(name, module, parent),
               "cls": type(module).__name__, "params": params, "tensors": own, "children": children}
        if (g := groups(path, config)) and out["kind"] in ("linear", "lm_head"):
            out["groups"] = g
        return out

    root = node("", "", model, None)
    return {
        "model": {"ref": source.ref, "revision": source.revision, "arch": type(model).__name__,
                  "config": {k: getattr(config, k) for k in CONFIG_KEYS if getattr(config, k, None) is not None},
                  "params": sum(t["params"] for t in tensors.values())},
        "root": root,
        "tensors": tensors,
    }
