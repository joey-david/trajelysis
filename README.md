<p align="center">Open any Hugging Face language model as a map of its weights, then talk to it and step through its answer, layer by layer.</p>

<p align="center"><img src="docs/demo.webp" alt="Qwen3-0.6B: zooming from the whole model to single weights, the forward pass travelling through the 3D tower, an answer streaming in, then the logit lens and attribution tools" width="100%"></p>

## Quickstart

```bash
uv sync
npm --prefix web install && npm --prefix web run build
uv run loupe Qwen/Qwen3-1.7B
```

Any hub id or local folder works in place of `Qwen/Qwen3-1.7B`.

"Connect an agent" (bottom right) gives a prompt to copy that lets Claude Code, Codex or any agent with curl inspect and edit the model through the same tools, which `loupe-mcp` also serves over MCP.
