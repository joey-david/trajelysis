"""Run configuration: YAML on disk, merged over documented defaults."""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml


DEFAULTS: dict[str, Any] = {
    "model": {
        "label": None,  # short name for figures; defaults to the last part of the model id
        "backend": "vllm",  # vllm | hf
        "dtype": "bfloat16",
        "max_model_len": 16384,
        "gpu_memory_utilization": 0.9,
        "trust_remote_code": False,
    },
    "dataset": {"source": "hf", "split": "test", "adapter": "math_qa"},
    "prompt": {"mode": "chat", "system": "", "instruction": ""},
    "task": {
        # How answers are read and compared: boxed | numeric | choice | regex.
        "answer": "boxed",
        "answer_regex": None,
        # Token that closes the reasoning span; null for models without one.
        "think_end": "</think>",
        # Text that makes the model answer at once; default chosen from ``answer``.
        "forced_suffix": None,
    },
    "sampling": {
        "traces_per_item": 2,
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "max_new_tokens": 8192,
        "seed": 0,
    },
    "branching": {
        "max_cuts": 20,  # prefixes resampled per trace
        "samples": 16,  # continuations per prefix
        "forced_samples": 4,  # early-answer readouts per prefix
        "forced_max_tokens": 48,
        "batch_traces": 32,
        # Branch only problems with mixed outcomes, e.g. {"solve_rate": [0.1, 0.9], "per_item": 2}.
        "select": None,
    },
    "capture": {
        "enabled": True,
        "token_layers": [0.5],  # fractions of depth kept along the whole trace
        "token_stride": 8,
        "dtype": "float16",
    },
    "analysis": {
        "commit_threshold": 0.8,
        # Share of forced answers equal to the final answer for it to count as already known.
        "known_threshold": 0.75,
        # Continuations without an answer: "exclude" them, or "count" them as an outcome.
        "censored": "exclude",
        "fork_js": 0.1,
        "fork_alpha": 0.01,
        "group_by": "level",  # item metadata field used to break results down
        "probe_folds": 5,
        "path_smooth_tokens": 128,  # moving-average window for the latent paths view
        "probe_pca": None,  # components kept before the ridge; None keeps all
        "seed": 0,
    },
}


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a config file, or a run folder's ``config.yaml``."""
    path = Path(path)
    if path.is_dir():
        path = path / "config.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    cfg = deep_merge(DEFAULTS, raw)
    cfg["name"] = str(raw.get("name") or path.stem)
    return cfg


def model_path(model_cfg: dict[str, Any]) -> str:
    """Resolve the weights location for a model name.

    ``TRAJELYSIS_MODEL_ROOT`` points at a local mirror laid out like the Hub
    (for example ``$DSDIR/HuggingFace_Models`` on Jean-Zay); when the model
    exists there it is loaded offline from that folder.
    """
    if model_cfg.get("path"):
        return str(model_cfg["path"])
    name = str(model_cfg["name"])
    root = os.environ.get("TRAJELYSIS_MODEL_ROOT")
    if root and (Path(root) / name).is_dir():
        return str(Path(root) / name)
    return name
