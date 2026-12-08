"""A chat with Claude that can operate the open model through the same tools as the page.

The loop is written by hand rather than with the SDK's tool runner so that it uses the registry's JSON schemas
directly, the same ones the HTTP API and the MCP server expose. Credentials come from the environment
(ANTHROPIC_API_KEY or an `ant auth login` profile); LOUPE_CHAT_MODEL overrides the model.
"""

from __future__ import annotations

import json
import os

import anthropic

from loupe.tools import TOOLS, Context, call

MODEL = os.environ.get("LOUPE_CHAT_MODEL", "claude-opus-5-5")
SYSTEM = """You operate Loupe, a tool for inspecting and editing an open-weights language model that is loaded locally.
Use the tools to look at the model, change it, and run prompts to see what the change does. Edits are undoable.
Before bulk edits, say briefly what you will change. After running a prompt, report what changed in plain words,
with the numbers that matter (probabilities, KL). Keep replies short."""


class Chat:
    def __init__(self):
        self.messages: list = []
        self.client: anthropic.Anthropic | None = None

    def reset(self) -> None:
        self.messages = []

    def send(self, ctx: Context, text: str, max_turns: int = 20) -> list[dict]:
        """Add a user message and run the loop until Claude stops calling tools; return what happened, in order."""
        if self.client is None:
            self.client = anthropic.Anthropic()
        self.messages.append({"role": "user", "content": text})
        events = []
        for _ in range(max_turns):
            response = self.client.beta.messages.create(
                model=MODEL,
                max_tokens=16000,
                system=SYSTEM,
                tools=[t.spec() for t in TOOLS.values()],
                messages=self.messages,
                output_config={"effort": "medium"},
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
            # Keep the whole content (thinking blocks included) so the next request is valid.
            self.messages.append({"role": "assistant", "content": response.content})
            events += [{"type": "text", "text": b.text} for b in response.content if b.type == "text"]
            if response.stop_reason == "refusal":
                events.append({"type": "error", "text": "The request was declined."})
                break
            if response.stop_reason == "pause_turn":
                continue
            uses = [b for b in response.content if b.type == "tool_use"]
            if response.stop_reason != "tool_use" or not uses:
                break
            results = []
            for u in uses:
                try:
                    out, error = call(ctx, u.name, dict(u.input)), False
                except Exception as err:
                    out, error = f"{type(err).__name__}: {err}", True
                events.append({"type": "tool", "name": u.name, "input": u.input, "error": error})
                content = out if isinstance(out, str) else json.dumps(out, default=str)[:20000]
                results.append({"type": "tool_result", "tool_use_id": u.id, "content": content, "is_error": error})
            self.messages.append({"role": "user", "content": results})
        return events
