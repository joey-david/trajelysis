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
        self.record: dict = {}
        self.stop = self.go = self.paused = False
        self.event, self.error = None, None
        self.until = "op"
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        return self._wait()

    def step(self, until: str = "op") -> dict:
        if until not in GRAINS:
            raise ValueError(f"until must be one of {list(GRAINS)}")
        if not self.thread:
            raise ValueError("no conversation: start one first")
        if self.event and self.event["kind"] == "done":
            return self.state()
        with self.cond:
            if self.paused:
                self.until, self.go, self.paused = until, True, False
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
            "event": self.event, "pass": self.passes, "prompt": self.prompt, "template": self.template,
            "tokens": [[tok.decode([int(t)]), int(t) in special] for t in self.ids],
            "record": {"order": r["order"], "lens": r["lens"], "token": r.get("token"), "curve": r.get("curve"),
                       **{k: {i: pack(v) for i, v in r[k].items()} for k in ("heads", "attn", "neurons")}} if r else None,
        }

    # ---------- the worker ----------

    def _pause(self, kind: str, index: int) -> None:
        """Stop here if the page asked to stop at this kind of point; wait, holding no lock, until told to go on."""
        self.event = {"kind": kind, "index": index, "layer": self.record["order"][index] if 0 <= index < len(self.record["order"]) else None}
        if kind not in GRAINS[self.until]:
            return
        live = self.live
        live.lock.release()
        try:
            with self.cond:
                self.paused = True
                self.cond.notify_all()
                self.cond.wait_for(lambda: self.go or self.stop)
                self.go = False
                if self.stop:
                    raise Stopped
        finally:
            live.lock.acquire()

    def _lens(self, h: torch.Tensor | None, top: int = 5) -> dict:
        """The stream read through the unembedding; kept so the pass's end can say how sure each point was."""
        self.record["points"].append(h)
        if h is None:
            return {"top": []}
        live = self.live
        norm = live.module(live.final_norm) if live.final_norm else (lambda x: x)
        unembed = live.model.get_output_embeddings()
        logits = unembed(norm(h.to(unembed.weight.dtype)))
        p = torch.softmax(logits.float(), -1)
        best = p.topk(top)
        return {"top": [[live.tokenizer.decode([int(j)]), float(v)] for v, j in zip(best.values, best.indices)]}

    def _note(self, kind: str, index: int, x: torch.Tensor) -> None:
        """Keep the last position's head sizes or neuron outputs for the page."""
        last = x[0, -1].float()
        if kind == "heads":
            self.record["heads"][index] = last.view(self.live.model.config.num_attention_heads, -1).norm(dim=-1).cpu().numpy()
        else:
            self.record["neurons"][index] = last.cpu().numpy()

    def _hooks(self) -> list:
        """Stops in every layer, active only for this worker (other runs pass straight through)."""
        live, me, hooks = self.live, threading.current_thread(), []
        last = lambda x: x[0, -1].float()  # noqa: E731
        norm_in: dict[int, torch.Tensor] = {}

        def mine(f):
            return lambda *a: f(*a) if threading.current_thread() is me else None

        def block_in(m, args, kwargs):
            norm_in.clear()
            index = self.record["at"] = self.record["at"] + 1
            if index == 0:
                h = last(args[0] if args else kwargs["hidden_states"])
                self.record["lens"].append({"kind": "embedding", "index": -1, **self._lens(h)})
                self._pause("embedding", -1)

        def block_out(m, args, output):
            index = self.record["at"]
            self.record["lens"].append({"kind": "layer", "index": index, **self._lens(last(output[0] if isinstance(output, tuple) else output))})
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
                self.record["attn"][self.record["at"]] = output[1][0, :, -1].float().cpu().numpy()

        def mlp_in(m, args):
            index = self.record["at"]
            mid = norm_in.get(id(args[0]))  # the MLP reads a norm of the stream; that norm's input is the stream
            self.record["lens"].append({"kind": "attention", "index": index, **self._lens(last(mid) if mid is not None else None)})
            self._pause("attention", index)

        def at_down(m, args):
            index = self.record["at"]
            self._note("neurons", index, args[0])
            self.held = args[0]
            try:
                self._pause("neurons", index)
            finally:
                self.held = None

        for i, layer in enumerate(live.layers):
            block = live.blocks[i]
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
                self.record = {"order": list(live.order), "at": -1, "lens": [], "points": [], "heads": {}, "attn": {}, "neurons": {}}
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
