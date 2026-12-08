"""A model's structure without its weights: the module tree, each module's tensors, and what their rows mean.

The model is built on the meta device from its config, so any architecture transformers knows gives its exact
module tree at no memory cost; tensor shapes and dtypes come from the checkpoint's safetensors headers.
"""

from __future__ import annotations

import re

import torch
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM

from loupe.source import Source

CONFIG_KEYS = ("model_type", "hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
               "num_key_value_heads", "head_dim", "vocab_size", "max_position_embeddings", "tie_word_embeddings",
               "rope_theta", "sliding_window", "rms_norm_eps")


MLP_NAMES = ("mlp", "feed_forward", "ffn", "block_sparse_moe")


def kind_of(name: str, module: nn.Module, parent: nn.Module | None) -> str:
    cls = type(module).__name__
    if isinstance(module, nn.Embedding):
        return "embedding"
    if "Norm" in cls:
        return "norm"
    if isinstance(module, nn.Linear) or cls == "Conv1D" or "Router" in cls:
        return "lm_head" if name == "lm_head" else "linear"
    if isinstance(module, nn.ModuleList):
        return "stack"
    if isinstance(parent, nn.ModuleList) and name.isdigit():
        return "block"
    if "Attention" in cls:
        return "attention"
    if "MLP" in cls or re.search(r"SparseMoe|MoeBlock|MoE$", cls) or name in MLP_NAMES:  # not Qwen3MoeForCausalLM
        return "mlp"
    return "module"


# What each matrix of a layer does, by its module name. "Read" matrices take the hidden state in and write heads
# or neurons; "write" matrices take heads or neurons back to the hidden state. GPT-2's c_proj and NeoX's dense
# mean the output projection in attention and the down projection in an MLP.
ROLES = {
    "q_proj": "q", "query": "q", "wq": "q", "k_proj": "k", "key": "k", "wk": "k", "v_proj": "v", "value": "v", "wv": "v",
    "c_attn": "qkv", "qkv_proj": "qkv", "query_key_value": "qkv", "Wqkv": "qkv", "W_pack": "qkv",
    "o_proj": "o", "out_proj": "o", "wo": "o",
    "gate_proj": "gate", "w1": "gate", "up_proj": "up", "w3": "up", "c_fc": "up", "fc1": "up", "fc_in": "up",
    "dense_h_to_4h": "up", "gate_up_proj": "gate_up",
    "down_proj": "down", "w2": "down", "fc2": "down", "fc_out": "down", "dense_4h_to_h": "down",
}
WRITES = {"o", "down"}


def role_of(name: str, parent_kind: str) -> str | None:
    if name in ("c_proj", "dense"):
        return {"attention": "o", "mlp": "down"}.get(parent_kind)
    if name == "gate" and parent_kind == "mlp":  # a mixture of experts' router
        return "router"
    return ROLES.get(name)


def in_axis(module: nn.Module) -> int:
    """The weight axis that meets the input: nn.Linear stores [out, in], GPT-2's Conv1D [in, out]."""
    return 0 if type(module).__name__ == "Conv1D" else 1


def groups(role: str, axis_in: int, shape: list[int], config) -> dict | None:
    """Which rows or columns of a matrix belong to one attention head or one MLP neuron."""
    heads = getattr(config, "num_attention_heads", None)
    if role in ("q", "k", "v", "qkv", "o") and not heads:
        return None
    head_dim = getattr(config, "head_dim", None) or (config.hidden_size // heads if heads else 1)
    axis = axis_in if role in WRITES else 1 - axis_in  # heads and neurons lie along the side that is not hidden
    size = head_dim if role in ("q", "k", "v", "qkv", "o") else 1
    label = {"k": "kv head", "v": "kv head", "qkv": "qkv head", "router": "expert"}.get(role, "head" if size > 1 else "neuron")
    return {"axis": axis, "size": size, "count": shape[axis] // size, "label": label}


def walk(node: dict):
    yield node
    for child in node["children"]:
        yield from walk(child)


def natural(name: str) -> list:
    """Sort key that puts experts.2 before experts.10."""
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name)]


def graft(root: dict, loose: list[str], tensors: dict, available: dict, config) -> None:
    """Hang checkpoint tensors that no parameter claimed on the tree by their names. These are mostly the experts
    of a mixture of experts, which transformers fuses into one 3D parameter while the checkpoint keeps one matrix
    per expert. They can be viewed but not edited, since the model in memory holds them differently."""
    index = {n["path"]: n for n in walk(root)}
    for name in sorted(loose, key=natural):
        owner, _, role = name.rpartition(".")
        if owner in index and index[owner]["tensors"]:
            continue  # extra tensors of a module already shown, such as quantisation scales
        parts = owner.split(".")
        for i in range(1, len(parts) + 1):
            path = ".".join(parts[:i])
            if path in index:
                continue
            parent = index.get(".".join(parts[:i - 1]), root)
            seg = parts[i - 1]
            kind = ("linear" if i == len(parts) and len(available[name].shape) == 2 else
                    "experts" if seg == "experts" else "mlp" if parent["kind"] == "experts" or seg in MLP_NAMES else "module")
            node = {"path": path, "name": seg, "kind": kind, "cls": "", "params": 0, "tensors": [], "children": [], "loose": True}
            if kind == "linear" and (r := role_of(seg, "mlp" if parent["kind"] in ("mlp", "experts") else parent["kind"])):
                node["role"], node["in_axis"] = r, 1
                if g := groups(r, 1, list(available[name].shape), config):
                    node["groups"] = g
            parent["children"].append(node)
            index[path] = node
        info = available[name]
        tensors[name] = {"shape": list(info.shape), "dtype": info.dtype, "params": info.size}
        index[owner]["tensors"].append({"role": role, "tensor": name, "tied": False})

    def total(n: dict) -> int:
        n["params"] = sum(tensors[t["tensor"]]["params"] for t in n["tensors"] if not t["tied"]) + sum(map(total, n["children"]))
        return n["params"]
    total(root)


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
    kinds: dict[int, str] = {}  # module identity -> kind, so children are read in their parent's context

    def node(path: str, name: str, module: nn.Module, parent: nn.Module | None) -> dict | None:
        kind = kinds[id(module)] = kind_of(name, module, parent)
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
        out = {"path": path, "name": name or type(module).__name__, "kind": kind,
               "cls": type(module).__name__, "params": params, "tensors": own, "children": children}
        if out["kind"] == "linear" and (role := role_of(name, kinds.get(id(parent), ""))) and own:
            weight = next((t for t in own if t["role"] == "weight"), own[0])
            out["role"], out["in_axis"] = role, in_axis(module)
            shape = tensors[weight["tensor"]]["shape"]
            if len(shape) == 2 and (g := groups(role, out["in_axis"], shape, config)):
                out["groups"] = g
        return out

    root = node("", "", model, None)
    claimed = set(tensors)
    if loose := [n for n in available if n not in claimed]:
        graft(root, loose, tensors, available, config)
    return {
        "model": {"ref": source.ref, "revision": source.revision, "arch": type(model).__name__,
                  "config": {k: getattr(config, k) for k in CONFIG_KEYS if getattr(config, k, None) is not None},
                  "params": sum(t["params"] for t in tensors.values())},
        "root": root,
        "tensors": tensors,
    }
