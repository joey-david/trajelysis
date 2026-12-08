# Loupe

A map of a language model's weights. Open any safetensors model from the Hugging Face hub and zoom, without
cuts, from the whole model to its layers, heads, MLP neurons, norms and embedding table, down to single
weights and their values.

```bash
uv sync
npm --prefix web install && npm --prefix web run build   # the viewer, built into src/loupe/static
uv run loupe Qwen/Qwen3-1.7B                              # or any hub id or local folder
```

The first run downloads the model into the Hugging Face cache (models over 8 GB are read tensor by tensor as you
look at them) and builds a tile pyramid per tensor under `~/.cache/loupe`.

Each tensor is drawn as a matrix at one map unit per weight, so areas match parameter counts. In a block, q, k
and v are drawn transposed so each head is a vertical band above its columns of o; gate and up are transposed
so MLP neuron *i* is one vertical line through gate, up and down. Hue is the sign of the weights, brightness
their size against the tensor's typical size; where a pixel covers many weights of mixed sign it turns grey.

Wheel or pinch zooms, drag pans, double-click flies into the module under the cursor, Escape flies out, `0`
shows the whole model and `/` searches (`12 mlp`, `3 head 5`, `embedding`).

Click the map to select a weight, a neuron or head, a matrix or a layer, and edit it in the panel on the right:
set or scale weights, scale or clamp a neuron's or head's output, skip a layer. The model loads into memory on
the first run of a prompt; each edit reruns the prompt and shows next-token probabilities before and after, KL,
and both continuations. Edits are undoable, and Export saves the edited model to `~/loupe-exports` as a folder
transformers can load. The Neurons view shows every MLP neuron's output at the last prompt token; click one to
see the tokens it raises and lowers and where it fired. Click the model name to open another from the hub.

Agents get the same operations as tools: `GET /api/tools` lists them and `POST /api/tools/<name>` calls one.
The Chat tab runs Claude on them (it needs `ANTHROPIC_API_KEY` or `ant auth login`; `LOUPE_CHAT_MODEL` picks
the model), and `loupe-mcp` serves them over MCP to any other agent, acting on the running Loupe:

```bash
claude mcp add loupe -- uv --directory /path/to/loupe run loupe-mcp
```

Trajelysis, the reasoning-trace study this repository held before, is on the `trajelysis` branch.
