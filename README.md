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

Each tensor is drawn as a matrix at one map unit per weight, so areas match parameter counts. In a layer, heads
and neurons run across and the hidden state down: each head is a vertical band through q, k, v and o, and MLP
neuron *i* is one vertical line through gate, up and down. Loupe reads each projection's role from its name
(Llama, Qwen, Mistral, Gemma, Phi-3's fused qkv, GPT-2's transposed Conv1D, NeoX), and lays out a mixture of
experts as a grid of small MLPs. Hue is the sign of the weights, brightness their size against the tensor's
typical size; where a pixel covers many weights of mixed sign it turns grey.

Wheel or pinch zooms, drag pans, double-click flies into the module under the cursor, Escape flies out, `0`
shows the whole model and `/` searches (`12 mlp`, `3 head 5`, `embedding`).

"Talk to the model" opens a chat that answers one step at a time. Step by op (heads, attention, neurons, the
layer's output), sublayer, layer, token or whole answer, or press Play; the map lights what has run, outlines the
part running now and darkens the rest, and the panel shows what the model would say if it stopped there and
which earlier tokens each head read. The answer runs inside the real forward pass, paused between steps, so any
edit made while it waits (silencing heads or neurons for this pass or from then on, or anything an agent does)
acts on what runs next, and it carries on from there.

Agents edit the model. "Operate with Claude Code, Codex or agy" (bottom right) copies a prompt to paste into
any agent that can run curl. It points the agent to `/agent.md`, a guide written from the tool registry: the
agent can scale, zero or clamp weights, neurons and heads, skip, repeat or reorder layers, merge key and value
heads (down to multi-query attention), run prompts to compare outputs before and after, undo, and export the
edited model. Its edits redraw the map as it makes them. Each prompt it runs lights the neurons and heads that
fired, in green on the map (the legend's switch hides them), and the Neurons view shows every MLP neuron's output. `loupe-mcp` serves the same tools over MCP for agents
you would rather configure once: `claude mcp add loupe -- uv --directory /path/to/loupe run loupe-mcp`.

Trajelysis, the reasoning-trace study this repository held before, is on the `trajelysis` branch.
