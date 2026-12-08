# Loupe

A map of a language model's weights. Open any safetensors model from the Hugging Face hub and zoom, without
cuts, from the whole model to its layers, heads, MLP neurons, norms and embedding table, down to single
weights and their values.

```bash
uv sync
npm --prefix web install && npm --prefix web run build   # the viewer, built into src/loupe/static
uv run loupe Qwen/Qwen3-1.7B                              # or any hub id or local folder
```

Nothing is downloaded up front. Each tile is read from the hub by byte ranges as it comes on screen, at the
detail shown: full detail reads exact row bands, coarser views read one or two rows from each block of weights,
so a model seen whole costs a small fraction of its size. Tiles are kept under `~/.cache/loupe`; models already
in the Hugging Face cache get exact pyramids instead.

Each tensor is drawn as a matrix at one map unit per weight, so areas match parameter counts. In a block, q, k
and v are drawn transposed so each head is a vertical band above its columns of o; gate and up are transposed
so MLP neuron *i* is one vertical line through gate, up and down. Hue is the sign of the weights, brightness
their size against the tensor's typical size; where a pixel covers many weights of mixed sign it turns grey.

Wheel or pinch zooms, drag pans, double-click flies into the module under the cursor, Escape flies out, `0`
shows the whole model and `/` searches (`12 mlp`, `3 head 5`, `embedding`).

Agents edit the model. "Operate with Claude Code, Codex or agy" (bottom right) copies a prompt to paste into
any agent that can run curl. It points the agent to `/agent.md`, a guide written from the tool registry: the
agent can scale, zero or clamp weights, neurons and heads, skip layers, run prompts to compare outputs before and
after, undo, and export the edited model. Its edits redraw the map as it makes them, and the Neurons view shows
every MLP neuron's output on the latest prompt. `loupe-mcp` serves the same tools over MCP for agents
you would rather configure once: `claude mcp add loupe -- uv --directory /path/to/loupe run loupe-mcp`.

Trajelysis, the reasoning-trace study this repository held before, is on the `trajelysis` branch.
