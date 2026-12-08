"""Sampling backends. vLLM is the fast path; plain Transformers runs anywhere."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from trajelysis.config import model_path


@dataclass(slots=True)
class Request:
    prompt_ids: list[int]
    n: int
    max_tokens: int
    temperature: float
    top_p: float = 1.0
    top_k: int = -1
    seed: int = 0


@dataclass(slots=True)
class Completion:
    text: str
    token_ids: list[int]
    finish: str  # "stop" or "length"


class VLLMBackend:
    def __init__(self, model_cfg: dict[str, Any]):
        from vllm import LLM

        self.max_len = int(model_cfg["max_model_len"])
        self.llm = LLM(
            model=model_path(model_cfg),
            dtype=str(model_cfg["dtype"]),
            max_model_len=self.max_len,
            gpu_memory_utilization=float(model_cfg["gpu_memory_utilization"]),
            trust_remote_code=bool(model_cfg["trust_remote_code"]),
            enable_prefix_caching=True,  # continuations share long prefixes
            seed=0,
        )
        self.tokenizer = self.llm.get_tokenizer()

    def generate(self, requests: list[Request]) -> list[list[Completion]]:
        from vllm import SamplingParams

        prompts = [{"prompt_token_ids": r.prompt_ids} for r in requests]
        params = [
            SamplingParams(
                n=r.n,
                temperature=r.temperature,
                top_p=r.top_p,
                top_k=r.top_k if r.top_k and r.top_k > 0 else -1,
                max_tokens=max(1, min(r.max_tokens, self.max_len - len(r.prompt_ids))),
                seed=r.seed,
            )
            for r in requests
        ]
        outputs = self.llm.generate(prompts, params, use_tqdm=True)
        return [
            [Completion(o.text, list(o.token_ids), o.finish_reason or "stop") for o in out.outputs]
            for out in outputs
        ]


class HFBackend:
    """Slow but dependency-light sampling with ``model.generate``."""

    def __init__(self, model_cfg: dict[str, Any]):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        path = model_path(model_cfg)
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=bool(model_cfg["trust_remote_code"]))
        self.model = AutoModelForCausalLM.from_pretrained(
            path, dtype=getattr(torch, str(model_cfg["dtype"])), device_map=model_cfg.get("device_map", "auto"),
            trust_remote_code=bool(model_cfg["trust_remote_code"]),
        ).eval()

    def generate(self, requests: list[Request]) -> list[list[Completion]]:
        torch = self.torch
        eos = self.tokenizer.eos_token_id
        pad = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else eos
        results = []
        for r in requests:
            torch.manual_seed(r.seed)
            ids = torch.tensor([r.prompt_ids], device=self.model.device)
            sample = r.temperature > 0
            out = self.model.generate(
                ids,
                attention_mask=torch.ones_like(ids),
                do_sample=sample,
                temperature=r.temperature if sample else None,
                top_p=r.top_p if sample else None,
                top_k=r.top_k if sample and r.top_k > 0 else None,
                max_new_tokens=r.max_tokens,
                num_return_sequences=r.n,
                pad_token_id=pad,
            )
            completions = []
            for row in out[:, len(r.prompt_ids):].tolist():
                finish = "length"
                if eos in row:
                    row, finish = row[: row.index(eos)], "stop"
                completions.append(Completion(self.tokenizer.decode(row), row, finish))
            results.append(completions)
        return results


def load_backend(model_cfg: dict[str, Any]):
    return VLLMBackend(model_cfg) if model_cfg["backend"] == "vllm" else HFBackend(model_cfg)
