"""Generation you can pause anywhere inside the forward pass, change, and continue.

The model's own forward runs in a worker thread; hooks on its modules stop it at points in each layer:

- "embedding": the stream before the first layer;
- "heads": each head's output, before attention's output projection mixes them;
- "attention": the stream after attention is added (and the heads' attention weights);
- "neurons": each MLP neuron's output, before the down projection;
- "layer": the stream after the layer;
- "token": the pass is over and the next token is chosen;
- "done": the answer is finished.

`step(until)` runs to the next stop of a kind: "op" stops at every one, "sublayer" after attention and after
each layer, "layer" after each layer, "token" after each pass, "answer" at the end. While paused the worker
holds no lock, so every edit tool works: changed weights and new neuron or head edits act on whatever runs next,
and `poke` changes the heads or neurons the paused pass is about to use. Layer order changes take effect from
the next pass. Each pass reuses the key-value cache of the ones before, so earlier tokens keep what they were
computed with; once the layer order changes, each pass recomputes the whole conversation instead.

At each stop the stream is read through the unembedding (the "logit lens"), and the pass's head sizes,
attention weights and neuron outputs are kept for the page to light the map.
"""

from __future__ import annotations

import base64
import threading
import time

import numpy as np
import torch
from transformers import DynamicCache

from loupe.live import Live

GRAINS = {
    "op": {"embedding", "heads", "attention", "neurons", "layer", "token", "done"},
    "sublayer": {"embedding", "attention", "layer", "token", "done"},
    "layer": {"embedding", "layer", "token", "done"},
    "token": {"token", "done"},
    "answer": {"done"},
}
MAX_CONTEXT = 2048
RANK = {"heads": 0, "attention": 1, "neurons": 2, "layer": 3}  # order of the stops within a layer
READS = ("q", "k", "v", "qkv", "o", "gate", "up", "gate_up", "down")  # projections whose input flow is drawn
FLOW_BINS = 128  # a flow map is at most this many cells on a side


class Stopped(Exception):
    """Raised inside the worker when a new conversation replaces it."""


class Stepper:
    def __init__(self, live: Live):
        self.live = live
        self.cond = threading.Condition()
        self.thread: threading.Thread | None = None
        self.until = "op"
        self.go = False  # the page asked to continue
        self.paused = False
        self.stop = False
        self.event: dict | None = None
        self.error: str | None = None
        self.held: torch.Tensor | None = None  # what the paused pass is about to use (heads or neurons)
        self.history: list[dict] = []
        self.seconds: float | None = None  # how long the latest whole pass took to compute, pauses left out
        self.idle = 0.0  # time the current pass has spent paused  # what each finished pass did (see _run), for diffs, lenses and lookups
        self.ids = torch.zeros(0, dtype=torch.long)  # the conversation so far, as tokens
        self.target: tuple[int, int] | None = None  # step on to this (layer index, stop rank) of the pass

    # ---------- control, from request threads ----------

    def start(self, messages: list[dict], tokens: int = 64, template: bool = True) -> dict:
        """Begin answering a conversation; pauses at the first stop."""
        live = self.live
        live.wait()
        self.close()
        tok = live.tokenizer
        template = bool(template and tok.chat_template)
        if template:
            ids = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True,
                                          enable_thinking=False)["input_ids"]  # Qwen3 would think aloud first
        else:
            ids = tok("".join(m["content"] for m in messages), return_tensors="pt")["input_ids"]
        self.ids = ids[0, -MAX_CONTEXT:]
        self.prompt, self.max_new, self.template = len(self.ids), tokens, template
        self.passes = 0
        self.history = []
        self.record: dict = {}
        self.stop = self.go = self.paused = False
        self.event, self.error = None, None
        self.until = "op"
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        return self._wait()

    def step(self, until: str = "op", to: dict | None = None) -> dict:
        """Run to the next stop of a kind, or with `to` ({index, kind}), to that point of the current pass."""
        if until not in GRAINS:
            raise ValueError(f"until must be one of {list(GRAINS)}")
        if not self.thread:
            raise ValueError("no conversation: start one first")
        if self.event and self.event["kind"] == "done":
            return self.state()
        with self.cond:
            if self.paused:
                self.target = (to["index"], RANK.get(to["kind"], 3)) if to else None
                self.until, self.go, self.paused = ("op" if to else until), True, False
                self.cond.notify_all()
        return self._wait()

    def poke(self, units: list[int], op: str, value: float) -> dict:
        """Scale or set heads (at a "heads" stop) or neurons (at a "neurons" stop) for the paused pass only."""
        if not self.paused or self.held is None:
            raise ValueError("pokes act on heads or neurons: step to a heads or neurons stop first")
        if op not in ("scale", "set"):
            raise ValueError("op must be scale or set")
        heads = self.live.model.config.num_attention_heads
        # [..., unit, values]: a head's slice of the features, or one neuron.
        x = self.held.view(*self.held.shape[:-1], heads, -1) if self.event["kind"] == "heads" else self.held.unsqueeze(-1)
        for u in units:
            if not 0 <= u < x.shape[-2]:
                raise ValueError(f"units must lie in 0..{x.shape[-2] - 1}")
            x[..., u, :] = x[..., u, :] * value if op == "scale" else value
        self._note(self.event["kind"], self.event["index"], self.held)  # show the pass as it now stands
        self._settle()
        return self.state()

    def close(self) -> None:
        """Stop the current answer (a new one is starting, or the model is closing)."""
        if self.thread:
            with self.cond:
                self.stop = True
                self.cond.notify_all()
            self.thread.join(timeout=30)
            self.thread = None

    def _wait(self) -> dict:
        with self.cond:
            self.cond.wait_for(lambda: self.paused or self.error is not None)
        if self.error:
            raise RuntimeError(self.error)
        return self.state()

    def state(self) -> dict:
        """Where the answer stands: the tokens so far, the stop it is paused at, and the current pass's record."""
        tok, special = self.live.tokenizer, set(self.live.tokenizer.all_special_ids)
        pack = lambda a: {"shape": list(a.shape), "data": base64.b64encode(a.astype(np.float16).tobytes()).decode()}  # noqa: E731
        r = self.record
        return {
            "event": self.event, "pass": self.passes, "prompt": self.prompt, "template": self.template, "seconds": self.seconds,
            "tokens": [[tok.decode([int(t)]), int(t) in special, int(t)] for t in self.ids],
            "record": {"order": r["order"], "lens": r["lens"], "token": r.get("token"), "curve": r.get("curve"),
                       **{k: {i: pack(v) for i, v in r[k].items()} for k in ("heads", "attn", "neurons")},
                       "resid": {i: {k: pack(v) for k, v in d.items()} for i, d in r["resid"].items()}} if r else None,
        }

    def flow(self, index: int) -> dict:
        """How much each part of each matrix of layer `index` (running order) carried in this pass: |W * x|, the
        size of every weight times the input it met, summed over cells of at most FLOW_BINS on a side, as uint8
        (square-root scaled, 255 at the 99th percentile). Laid out [out, in]."""
        inputs = self.record.get("inputs", {}).get(index) if self.record else None
        if not inputs:
            return {}
        live, out = self.live, {}
        with live.lock, torch.no_grad():
            layer = live.layers[self.record["order"][index]]
            for role, x in inputs.items():
                w = live.linear(layer[role]).float()
                m = (w * x.float().to(w.device)[None]).abs()
                bo, bi = min(FLOW_BINS, m.shape[0]), min(FLOW_BINS, m.shape[1])
                po, pi = -m.shape[0] % bo, -m.shape[1] % bi  # pad so the bins divide evenly
                m = torch.nn.functional.pad(m, (0, pi, 0, po))
                m = m.view(bo, m.shape[0] // bo, bi, m.shape[1] // bi).sum((1, 3))
                top = torch.quantile(m.flatten()[:: max(1, m.numel() // 4096)], 0.99).clamp(min=1e-12)
                cells = (255 * (m / top).clamp(max=1).sqrt()).to(torch.uint8).cpu().numpy()
                out[role] = {"path": layer[role], "shape": [bo, bi], "data": base64.b64encode(cells.tobytes()).decode()}
        return out

    # ---------- the worker ----------

    def _pause(self, kind: str, index: int) -> None:
        """Stop here if the page asked to stop at this kind of point; wait, holding no lock, until told to go on."""
        self.event = {"kind": kind, "index": index, "layer": self.record["order"][index] if 0 <= index < len(self.record["order"]) else None}
        if kind not in GRAINS[self.until]:
            return
        if self.target and kind not in ("token", "done") and (index, RANK.get(kind, 3)) < self.target:
            return
        self.target = None
        self._settle()
        live = self.live
        live.lock.release()
        try:
            with self.cond:
                self.paused = True
                self.cond.notify_all()
                waited = time.perf_counter()
                self.cond.wait_for(lambda: self.go or self.stop)
                self.idle += time.perf_counter() - waited
                self.go = False
                if self.stop:
                    raise Stopped
        finally:
            live.lock.acquire()

    def _lens(self, kind: str, index: int, h: torch.Tensor | None) -> None:
        """A point where the stream is read through the unembedding; read when the pass next stops (see _settle),
        and kept so the pass's end can say how sure each point was."""
        self.record["points"].append(h)
        self.record["lens"].append({"kind": kind, "index": index, "top": [] if h is None else None})

    def _settle(self, top: int = 5) -> None:
        """Bring what the pass has kept so far from the device, all at once, and read its new lens points in one
        product with the unembedding. Hooks only keep tensors on the device: a copy to the host waits for the
        device to finish, and one per hook made a pass many times slower than the model."""
        r, live = self.record, self.live
        for key in ("heads", "attn", "neurons"):
            r[key] = {i: v.cpu().numpy() if torch.is_tensor(v) else v for i, v in r[key].items()}
        r["resid"] = {i: {k: v.cpu().numpy() if torch.is_tensor(v) else v for k, v in d.items()} for i, d in r["resid"].items()}
        new = [(l, h) for l, h in zip(r["lens"], r["points"]) if l["top"] is None]
        if new:
            norm = live.module(live.final_norm) if live.final_norm else (lambda x: x)
            unembed = live.model.get_output_embeddings()
            p = torch.softmax(unembed(norm(torch.stack([h for _, h in new]).to(unembed.weight.dtype))).float(), -1)
            best = p.topk(top)
            for (l, _), v, j in zip(new, best.values.tolist(), best.indices.tolist()):
                l["top"] = [[live.tokenizer.decode([t]), pv, t] for pv, t in zip(v, j)]

    def _note(self, kind: str, index: int, x: torch.Tensor) -> None:
        """Keep the last position's head sizes or neuron outputs for the page (on the device until _settle)."""
        last = x[0, -1].float()
        if kind == "heads":
            self.record["heads"][index] = last.view(self.live.model.config.num_attention_heads, -1).norm(dim=-1)
        else:
            self.record["neurons"][index] = last.clone()

    def _hooks(self) -> list:
        """Stops in every layer, active only for this worker (other runs pass straight through)."""
        live, me, hooks = self.live, threading.current_thread(), []
        last = lambda x: x[0, -1].float()  # noqa: E731
        norm_in: dict[int, torch.Tensor] = {}

        def mine(f):
            return lambda *a: f(*a) if threading.current_thread() is me else None

        def resid(index, part, h):
            self.record["resid"].setdefault(index, {})[part] = h

        def block_in(m, args, kwargs):
            norm_in.clear()
            index = self.record["at"] = self.record["at"] + 1
            h = last(args[0] if args else kwargs["hidden_states"])
            resid(index, "in", h)
            if index == 0:
                self._lens("embedding", -1, h)
                self._pause("embedding", -1)

        def block_out(m, args, output):
            index = self.record["at"]
            h = last(output[0] if isinstance(output, tuple) else output)
            resid(index, "out", h)
            self._lens("layer", index, h)
            self._pause("layer", index)

        def at_o(m, args):
            index = self.record["at"]
            self._note("heads", index, args[0])
            self.held = args[0]
            try:
                self._pause("heads", index)
            finally:
                self.held = None

        def attention_out(m, args, output):
            if isinstance(output, tuple) and len(output) > 1 and output[1] is not None:  # eager: (output, weights)
                self.record["attn"][self.record["at"]] = output[1][0, :, -1].float()

        def mlp_in(m, args):
            index = self.record["at"]
            mid = norm_in.get(id(args[0]))  # the MLP reads a norm of the stream; that norm's input is the stream
            if mid is not None:
                resid(index, "mid", last(mid))
            self._lens("attention", index, last(mid) if mid is not None else None)
            self._pause("attention", index)

        def at_down(m, args):
            index = self.record["at"]
            self._note("neurons", index, args[0])
            self.held = args[0]
            try:
                self._pause("neurons", index)
            finally:
                self.held = None

        def reads(role):
            def hook(m, args):  # the input each projection met, kept (a view, so pokes show) for its flow map
                self.record["inputs"].setdefault(self.record["at"], {})[role] = args[0][0, -1]
            return hook

        for i, layer in enumerate(live.layers):
            block = live.blocks[i]
            for role in READS:
                if role in layer:
                    hooks.append(live.module(layer[role]).register_forward_pre_hook(mine(reads(role))))
            hooks.append(block.register_forward_pre_hook(mine(block_in), with_kwargs=True))
            hooks.append(block.register_forward_hook(mine(block_out)))
            for child in block.children():
                if "Norm" in type(child).__name__:
                    hooks.append(child.register_forward_hook(mine(lambda m, a, o: norm_in.__setitem__(id(o), a[0]))))
            if "attention" in layer:
                hooks.append(live.module(layer["attention"]).register_forward_hook(mine(attention_out)))
            if "mlp" in layer:
                hooks.append(live.module(layer["mlp"]).register_forward_pre_hook(mine(mlp_in)))
            if "o" in layer:
                hooks.append(live.module(layer["o"]).register_forward_pre_hook(mine(at_o)))
            if "down" in layer:
                hooks.append(live.module(layer["down"]).register_forward_pre_hook(mine(at_down)))
        return hooks

    @torch.no_grad()
    def _run(self) -> None:
        live = self.live
        live.lock.acquire()
        mode = live.model.config._attn_implementation
        hooks: list = []
        try:
            live.model.set_attn_implementation("eager")  # the fused kernels don't hand back attention weights
            hooks = self._hooks()
            stops = {int(t) for t in np.atleast_1d(live.model.generation_config.eos_token_id or [])}
            cache, cached = None, 0
            for _ in range(self.max_new):
                if live.pending is not None:  # a layer order set during the last pass
                    live._arrange(live.pending)
                    live.pending = None
                live.mid_pass = True
                self.passes += 1
                began, self.idle = time.perf_counter(), 0.0
                self.record = {"order": list(live.order), "at": -1, "lens": [], "points": [], "heads": {}, "attn": {}, "neurons": {},
                               "resid": {}, "inputs": {}}
                if live.order == list(range(len(live.order))) and (cache is not None or cached == 0):
                    # The new tokens only, attending to the cache of the ones before.
                    if cache is None:
                        cache = DynamicCache(config=live.model.config)
                    out = live.model(self.ids[cached:][None].to(live.device), past_key_values=cache, use_cache=True)
                    cached = len(self.ids)
                else:  # a reordered stack can't share cache slots: run the whole conversation
                    cache = None
                    cached = -1
                    out = live.model(self.ids[None].to(live.device), use_cache=False)
                live.mid_pass = False
                self._settle()
                logits = out.logits[0, -1].float()
                chosen = int(logits.argmax())
                self.ids = torch.cat([self.ids, torch.tensor([chosen])])
                # How sure each point of the pass was of the token finally chosen: where the answer formed.
                points = self.record.pop("points")
                known = [p for p in points if p is not None]
                if known:
                    unembed = live.model.get_output_embeddings()
                    norm = live.module(live.final_norm) if live.final_norm else (lambda x: x)
                    sure = iter(torch.softmax(unembed(norm(torch.stack(known).to(unembed.weight.dtype))).float(), -1)[:, chosen].tolist())
                    self.record["curve"] = [next(sure) if p is not None else None for p in points]
                self.record["token"] = live.tokenizer.decode([chosen])
                # The pass's own time, its pauses left out: what the page calls real time.
                self.seconds = time.perf_counter() - began - self.idle
                # What this pass did, kept for comparing it after edits, word lenses and concept lookups: the input
                # length and choice, the output distribution, each layer's neurons, head inputs and output stream
                # at the last position, and the stream at every lens point.
                kept = [(l["kind"], l["index"]) for l, h in zip(self.record["lens"], points) if h is not None]
                self.history.append({
                    "length": len(self.ids) - 1, "chosen": chosen, "order": self.record["order"],
                    "logprobs": torch.log_softmax(logits, -1).half().cpu(),
                    "neurons": dict(self.record["neurons"]),
                    "z": {i: x["o"].float().cpu().numpy() for i, x in self.record["inputs"].items() if "o" in x},
                    "out": {i: r["out"] for i, r in self.record["resid"].items() if "out" in r},
                    "points": torch.stack(known).half().cpu() if known else None, "kinds": kept,
                })
                self.record["points"] = []
                self._pause("token", len(self.record["order"]))
                if chosen in stops:
                    break
            self.record.pop("points", None)
            self.event = {"kind": "done", "index": len(self.record.get("order", [])), "layer": None}
            with self.cond:
                self.paused = True
                self.cond.notify_all()
        except Stopped:
            pass
        except Exception as err:  # report to the page rather than die silently
            self.error = f"{type(err).__name__}: {err}"
            with self.cond:
                self.cond.notify_all()
        finally:
            live.mid_pass = False
            if live.pending is not None:
                live._arrange(live.pending)
                live.pending = None
            for h in hooks:
                h.remove()
            live.model.set_attn_implementation(mode)
            live.lock.release()
