"""GPU stages of a run: sample traces, resample their prefixes, capture states.

Every stage is resumable and shardable: ``shard=(i, n)`` handles items whose
index is ``i`` modulo ``n`` and appends to ``<stage>/part-i.jsonl``.
"""

from __future__ import annotations

import zlib
from pathlib import Path
from typing import Any

from trajelysis.answers import canonical, equivalent, extract, extract_forced, forced_suffix
from trajelysis.backends import Completion, Request, load_backend
from trajelysis.config import load_config
from trajelysis.cuts import think_end_index, trace_cuts
from trajelysis.io import append_jsonl, iter_parts, part_path, read_jsonl
from trajelysis.prompts import build_prompt

HEAD_CHARS = 240  # characters of each alternative continuation kept for display


def seed_for(*parts: Any) -> int:
    return zlib.crc32("|".join(map(str, parts)).encode()) & 0x7FFFFFFF


def token_id(tokenizer, text: str | None) -> int | None:
    if not text:
        return None
    ids = tokenizer.encode(text, add_special_tokens=False)
    return ids[0] if len(ids) == 1 else None


def decode(tok, ids: list[int]) -> str:
    """Decode generated ids; char offsets of cuts are measured on this same text."""
    if ids and ids[-1] == tok.eos_token_id:
        ids = ids[:-1]
    return tok.decode(ids, skip_special_tokens=False)


def sample_traces(run: Path, shard: tuple[int, int] = (0, 1)) -> None:
    """Stage 1: draw ``traces_per_item`` full reasoning traces per item."""
    cfg = load_config(run)
    items = read_jsonl(run / "dataset.jsonl")
    done = {row["item_id"] for row in iter_parts(run / "traces")}
    todo = [it for i, it in enumerate(items) if i % shard[1] == shard[0] and it["id"] not in done]
    if not todo:
        print("traces: nothing to do")
        return

    backend = load_backend(cfg["model"])
    tok, s, task = backend.tokenizer, cfg["sampling"], cfg["task"]
    think_id = token_id(tok, task.get("think_end"))
    prompts = [build_prompt(it, cfg["prompt"], tok) for it in todo]
    prompt_ids = [tok.encode(p, add_special_tokens=False) for p in prompts]
    requests = [
        Request(ids, int(s["traces_per_item"]), int(s["max_new_tokens"]), float(s["temperature"]),
                float(s["top_p"]), int(s["top_k"]), seed_for(s["seed"], it["id"]))
        for it, ids in zip(todo, prompt_ids)
    ]
    rows = []
    for it, prompt, ids, outs in zip(todo, prompts, prompt_ids, backend.generate(requests)):
        for k, c in enumerate(outs):
            rows.append({
                "trace_id": f"{it['id']}#{k}",
                "item_id": it["id"],
                "k": k,
                "prompt": prompt,
                "prompt_ids": ids,
                "token_ids": c.token_ids,
                "text": decode(tok, c.token_ids),
                "finish": c.finish,
                "think_end": think_end_index(c.token_ids, think_id),
                "answer": extract(c.text, task),
            })
    append_jsonl(part_path(run / "traces", shard), rows)
    print(f"traces: wrote {len(rows)}")


def select_traces(traces: list[dict], items: dict[str, dict], select: dict | None, kind: str) -> list[dict]:
    """Finished traces to branch, optionally only from problems the model sometimes gets wrong.

    With ``select = {"solve_rate": [lo, hi], "per_item": k}`` a problem is kept
    when the share of its finished traces that reach the reference answer lies
    in ``[lo, hi]``; from each kept problem we take up to ``k`` traces,
    alternating correct and wrong ones so both outcomes are represented.
    """
    finished = [t for t in traces if t["finish"] == "stop" and t["answer"] is not None]
    if not select:
        return finished
    lo, hi = select.get("solve_rate", (0.0, 1.0))
    per_item = int(select.get("per_item", 2))
    by_item: dict[str, list[dict]] = {}
    for t in finished:
        by_item.setdefault(t["item_id"], []).append(t)
    chosen = []
    for item_id, ts in by_item.items():
        gold = canonical(items[item_id]["gold_answer"], kind)
        right = [t for t in ts if equivalent(canonical(t["answer"], kind), gold, kind)]
        wrong = [t for t in ts if t not in right]
        if len(ts) < 2 or not lo <= len(right) / len(ts) <= hi:
            continue
        # Interleave correct and wrong traces, in sampling order, up to per_item.
        pairs = [t for pair in zip(right, wrong) for t in pair] + right[len(wrong):] + wrong[len(right):]
        chosen += pairs[:per_item]
    return chosen


def branch_traces(run: Path, shard: tuple[int, int] = (0, 1)) -> None:
    """Stage 2: at each cut of each trace, resample continuations and force answers."""
    cfg = load_config(run)
    b, s, task = cfg["branching"], cfg["sampling"], cfg["task"]
    items = {it["id"]: it for it in read_jsonl(run / "dataset.jsonl")}
    traces = sorted(iter_parts(run / "traces"), key=lambda r: r["trace_id"])
    done = {row["trace_id"] for row in iter_parts(run / "branches")}
    # Only finished traces with an answer define a final answer to commit to.
    chosen = select_traces(traces, items, b.get("select"), task["answer"])
    todo = [t for i, t in enumerate(chosen) if i % shard[1] == shard[0] and t["trace_id"] not in done]
    if not todo:
        print("branches: nothing to do")
        return

    backend = load_backend(cfg["model"])
    tok = backend.tokenizer
    think_id = token_id(tok, task.get("think_end"))
    suffix_ids = tok.encode(forced_suffix(task), add_special_tokens=False)
    budget = int(s["max_new_tokens"])

    for start in range(0, len(todo), int(b["batch_traces"])):
        chunk = todo[start : start + int(b["batch_traces"])]
        plan, requests = [], []
        for t in chunk:
            for c, pos in enumerate(trace_cuts(t["token_ids"], tok, think_id, int(b["max_cuts"]))):
                prefix = t["prompt_ids"] + t["token_ids"][:pos]
                plan.append((t, c, pos))
                requests.append(Request(prefix, int(b["samples"]), max(512, budget - pos), float(s["temperature"]),
                                        float(s["top_p"]), int(s["top_k"]), seed_for(s["seed"], t["trace_id"], c, "s")))
                requests.append(Request(prefix + suffix_ids, int(b["forced_samples"]), int(b["forced_max_tokens"]),
                                        float(s["temperature"]), float(s["top_p"]), int(s["top_k"]),
                                        seed_for(s["seed"], t["trace_id"], c, "f")))
        outputs = backend.generate(requests)
        rows = []
        for (t, c, pos), conts, forced in zip(plan, outputs[0::2], outputs[1::2]):
            rows.append(branch_row(t, c, pos, conts, forced, tok, task))
        append_jsonl(part_path(run / "branches", shard), rows)
        print(f"branches: {start + len(chunk)}/{len(todo)} traces")


def branch_row(t: dict, c: int, pos: int, conts: list[Completion], forced: list[Completion], tok, task: dict) -> dict:
    prefix_text = decode(tok, t["token_ids"][:pos])
    return {
        "trace_id": t["trace_id"],
        "item_id": t["item_id"],
        "cut": c,
        "pos": pos,
        "char": len(prefix_text),
        "answers": [extract(prefix_text + x.text, task) for x in conts],
        "lengths": [len(x.token_ids) for x in conts],
        "finish": [x.finish for x in conts],
        "heads": [x.text[:HEAD_CHARS] for x in conts],
        "forced": [extract_forced(x.text, task) for x in forced],
    }


def capture_states(run: Path, shard: tuple[int, int] = (0, 1)) -> None:
    """Stage 3: one teacher-forced pass per trace; keep states at cuts and a token stride."""
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from trajelysis.config import model_path

    cfg = load_config(run)
    cap, task, b = cfg["capture"], cfg["task"], cfg["branching"]
    out_dir = run / "capture"
    (out_dir / "states").mkdir(parents=True, exist_ok=True)
    branched = {row["trace_id"] for row in iter_parts(run / "branches")}
    done = {row["trace_id"] for row in iter_parts(out_dir)}
    traces = sorted(iter_parts(run / "traces"), key=lambda r: r["trace_id"])
    todo = [t for i, t in enumerate(traces) if i % shard[1] == shard[0]
            and t["trace_id"] in branched and t["trace_id"] not in done]
    if not todo:
        print("capture: nothing to do")
        return

    path = model_path(cfg["model"])
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=bool(cfg["model"]["trust_remote_code"]))
    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.bfloat16, device_map="auto", trust_remote_code=bool(cfg["model"]["trust_remote_code"])
    ).eval()
    think_id = token_id(tok, task.get("think_end"))
    store = getattr(np, cap["dtype"])
    n_layers = model.config.num_hidden_layers
    token_layers = sorted({int(round(f * n_layers)) for f in cap["token_layers"]})
    stride = int(cap["token_stride"])

    for t in todo:
        ids = t["prompt_ids"] + t["token_ids"]
        n_prompt, n_gen = len(t["prompt_ids"]), len(t["token_ids"])
        with torch.inference_mode():
            out = model(torch.tensor([ids], device=model.device), output_hidden_states=True)
            hidden = out.hidden_states  # n_layers + 1 tensors of [1, T, D]; index 0 is the embedding
            # Position n_prompt - 1 + j predicts generated token j.
            logits = out.logits[0, n_prompt - 1 : n_prompt - 1 + n_gen]
            targets = torch.tensor(t["token_ids"], device=logits.device)
            entropy, surprisal = token_uncertainty(logits, targets)
            del out, logits

            cuts = trace_cuts(t["token_ids"], tok, think_id, int(b["max_cuts"]))
            # The state that has read the prefix ``token_ids[:p]`` sits at its last token.
            cut_rows = torch.tensor([n_prompt - 1 + p for p in cuts], device=model.device)
            cut_states = torch.stack([h[0, cut_rows] for h in hidden], dim=1)
            tok_pos = list(range(0, n_gen, stride))
            tok_rows = torch.tensor([n_prompt - 1 + p for p in tok_pos], device=model.device)
            tok_states = torch.stack([hidden[layer][0, tok_rows] for layer in token_layers], dim=1)

        name = t["trace_id"].replace("/", "_").replace("#", "__")
        np.savez(
            out_dir / "states" / f"{name}.npz",
            cut_pos=np.array(cuts, dtype=np.int32),
            cut_states=cut_states.float().cpu().numpy().astype(store),
            token_pos=np.array(tok_pos, dtype=np.int32),
            token_layers=np.array(token_layers, dtype=np.int32),
            token_states=tok_states.float().cpu().numpy().astype(store),
            entropy=entropy.cpu().numpy().astype(np.float16),
            surprisal=surprisal.cpu().numpy().astype(np.float16),
        )
        append_jsonl(part_path(out_dir, shard), [{"trace_id": t["trace_id"], "file": f"states/{name}.npz",
                                                  "n_cuts": len(cuts), "layers": n_layers + 1}])
        del hidden, cut_states, tok_states
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    print(f"capture: wrote {len(todo)} traces")


def token_uncertainty(logits, targets, chunk: int = 1024):
    """Next-token entropy and surprisal, in nats, computed in chunks to bound memory."""
    import torch

    entropy, surprisal = [], []
    for i in range(0, len(targets), chunk):
        logp = torch.log_softmax(logits[i : i + chunk].float(), dim=-1)
        entropy.append(-(logp.exp() * logp).sum(-1))
        surprisal.append(-logp.gather(1, targets[i : i + chunk, None])[:, 0])
    return torch.cat(entropy), torch.cat(surprisal)
