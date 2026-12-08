"""Write the JSON the browser reads: one index plus one file per item."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA

from trajelysis.analysis.commitment import finished_answers
from trajelysis.answers import canonical
from trajelysis.io import write_json

MAX_ENTROPY_POINTS = 800


def safe_name(text: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in text)


def downsample(values: np.ndarray, limit: int) -> list[list[float]]:
    """``[[position, value], ...]`` keeping each window's maximum, so spikes survive."""
    if len(values) <= limit:
        return [[i, round(float(v), 3)] for i, v in enumerate(values)]
    edges = np.linspace(0, len(values), limit + 1).astype(int)
    return [[int(a + np.argmax(values[a:b])), round(float(values[a:b].max()), 3)] for a, b in zip(edges[:-1], edges[1:]) if b > a]


def smooth(x: np.ndarray, window: int) -> np.ndarray:
    """Trailing moving average along time; token identity dominates single states."""
    if window <= 1 or len(x) < 2:
        return x
    c = np.cumsum(np.concatenate([np.zeros((1, x.shape[1])), x]), axis=0)
    idx = np.arange(1, len(x) + 1)
    lo = np.maximum(idx - window, 0)
    return (c[idx] - c[lo]) / (idx - lo)[:, None]


def item_trajectories(records: list[dict], token_states: dict, smooth_tokens: int) -> dict[str, dict]:
    """3-D PCA of one item's smoothed hidden-state paths, fit jointly so traces share axes."""
    captured = [r for r in records if r["trace_id"] in token_states]
    if not captured:
        return {}
    layer_col = 0  # the shallowest stored token layer is the middle of the network
    blocks = []
    for r in captured:
        ts = token_states[r["trace_id"]]
        x = ts["states"][:, layer_col].astype(np.float32)
        x = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-6)
        stride = int(ts["pos"][1] - ts["pos"][0]) if len(ts["pos"]) > 1 else 1
        blocks.append(smooth(x, max(1, smooth_tokens // stride)))
    x = np.concatenate(blocks)
    if len(x) < 4:
        return {}
    coords = PCA(n_components=3, random_state=0).fit_transform(x - x.mean(0))
    out, offset = {}, 0
    for r, block in zip(captured, blocks):
        pos = token_states[r["trace_id"]]["pos"]
        xyz = coords[offset : offset + len(block)]
        offset += len(block)
        commit = np.interp(pos, r["pos"], r["p_final"])
        out[r["trace_id"]] = {
            "layer": int(token_states[r["trace_id"]]["layers"][layer_col]),
            "smooth": smooth_tokens,
            "pos": pos.tolist(),
            "xyz": np.round(xyz, 4).tolist(),
            "p_final": np.round(commit, 3).tolist(),
        }
    return out


def write_bundle(run: Path, cfg: dict, items: list[dict], traces: list[dict], branches: list[dict],
                 com: dict, summary: dict, probes: dict | None, dynamics: dict | None,
                 token_stats: dict, token_states: dict) -> None:
    out = run / "analysis" / "web"
    by_trace = {t["trace_id"]: t for t in traces}
    rows_by_trace: dict[str, list[dict]] = {}
    for row in branches:
        rows_by_trace.setdefault(row["trace_id"], []).append(row)
    recs_by_item: dict[str, list[dict]] = {}
    for rec in com["traces"]:
        recs_by_item.setdefault(rec["item_id"], []).append(rec)

    index_items = []
    for item in items:
        records = sorted(recs_by_item.get(item["id"], []), key=lambda r: r["trace_id"])
        if not records:
            continue
        classes = com["classes"][item["id"]]
        index_of = classes["index"]
        trajectories = item_trajectories(records, token_states, int(cfg["analysis"]["path_smooth_tokens"]))
        out_traces = []
        for rec in records:
            t = by_trace[rec["trace_id"]]
            rows = sorted(rows_by_trace[rec["trace_id"]], key=lambda r: r["cut"])
            kind = cfg["task"]["answer"]
            cuts = []
            for c, row in enumerate(rows):
                cut = {key: rec[key][c] for key in ("pos", "char", "dist", "forced_dist", "p_final", "p_gold", "entropy", "mention", "no_answer")}
                for key in ("latent_p_final", "latent_p_gold", "text_p_final"):
                    if key in rec:
                        cut[key] = rec[key][c]
                cut["heads"] = [{"text": h, "cls": index_of[canonical(a, kind)], "len": n}
                                for h, a, n in zip(row["heads"], finished_answers(row), row["lengths"])]
                cuts.append(cut)
            stats = token_stats.get(rec["trace_id"])
            out_traces.append({
                "trace_id": rec["trace_id"], "k": t["k"], "text": t["text"],
                "answer": t["answer"], "final": rec["final_class"], "correct": rec["correct"],
                "n_tokens": rec["n_tokens"], "span_end": rec["span_end"],
                "span_end_char": rows[-1]["char"] if rows else len(t["text"]),
                "cuts": cuts, "forks": rec["forks"], "clocks": rec["clocks"], "phases": rec["phases"],
                "token_entropy": downsample(stats["entropy"], MAX_ENTROPY_POINTS) if stats else None,
                "trajectory": trajectories.get(rec["trace_id"]),
            })
        file = f"items/{safe_name(item['id'])}.json"
        write_json(out / file, {"item": item, "classes": classes["classes"], "gold": classes["gold"], "traces": out_traces})
        index_items.append({
            "id": item["id"], "file": file, "question": item["question"][:400], "gold": item.get("gold_answer"),
            "meta": {k: v for k, v in item.get("meta", {}).items() if k in ("level", "subject", "category", "type")},
            "classes": classes["classes"][:12], "gold_class": classes["gold"],
            "traces": [{
                "trace_id": r["trace_id"], "correct": r["correct"], "final": r["final_class"],
                "n_tokens": r["n_tokens"], "span_end": r["span_end"],
                "clocks": {k: (v["frac"] if v else None) for k, v in r["clocks"].items()},
                "forks": sum(f["significant"] for f in r["forks"]),
                "max_js": max((f["js"] for f in r["forks"] if f["significant"]), default=0.0),
                "phase_tokens": r["phase_tokens"],
                "k": int(r["trace_id"].rsplit("#", 1)[1]),
                "p_final": r["p_final"], "p_gold": r["p_gold"], "frac": [p / max(r["span_end"], 1) for p in r["pos"]],
            } for r in records],
        })

    write_json(out / "index.json", {
        "run": {"name": cfg["name"], "model": cfg["model"]["name"], "dataset": cfg["dataset"].get("path"),
                "samples": cfg["branching"]["samples"], "max_cuts": cfg["branching"]["max_cuts"],
                "temperature": cfg["sampling"]["temperature"], "answer": cfg["task"]["answer"]},
        "summary": summary, "probes": probes, "dynamics": dynamics, "items": index_items,
    })
