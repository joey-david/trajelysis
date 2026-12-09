<p align="center">Open any Hugging Face language model as a map of its weights, then talk to it and step through its answer, layer by layer.</p>

<p align="center"><img src="docs/demo.webp" alt="Zooming from the whole of Qwen3-0.6B down to single weights, then stepping through its answer to a question" width="100%"></p>

## Quickstart

```bash
uv sync
npm --prefix web install && npm --prefix web run build
uv run loupe Qwen/Qwen3-1.7B   # any hub id or local folder
```

"Connect an agent" (bottom right) copies a prompt that lets Claude Code, Codex or any agent with curl inspect and edit the model through the same tools, which `loupe-mcp` also serves over MCP.
