"""Render a dataset item as model input text."""

from __future__ import annotations

from typing import Any


def build_prompt(item: dict[str, Any], prompt_cfg: dict[str, Any], tokenizer: Any) -> str:
    """Render ``item`` with the chat template, or as plain text when ``mode: plain``."""
    user = "\n\n".join(p for p in (item["question"], prompt_cfg.get("instruction", "")) if p)
    system = prompt_cfg.get("system", "")
    if prompt_cfg.get("mode", "chat") == "plain":
        return "\n\n".join(p for p in (system, user) if p) + "\n\n"
    messages = ([{"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": user}
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        **prompt_cfg.get("chat_template_kwargs", {}),
    )
