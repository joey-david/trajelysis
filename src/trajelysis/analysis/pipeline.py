"""``trajelysis analyze``: every CPU-side result of a run, from stored artifacts only."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from trajelysis.analysis.commitment import PHASES, analyze_commitment, entropy_bits, js_bits, stable_from
from trajelysis.analysis.dynamics import score_signals, transitions
from trajelysis.config import deep_merge, load_config
from trajelysis.io import iter_parts, read_jsonl, write_json


def load_capture(run: Path, records: list[dict]) -> tuple[dict, dict, dict]:
    """Cut states, token entropy/surprisal and token-level states per captured trace."""
    files = {row["trace_id"]: row["file"] for row in iter_parts(run / "capture")}
    states, token_stats, token_states = {}, {}, {}
    missing = 0
    for rec in records:
        if rec["trace_id"] not in files:
            continue
        if not (run / "capture" / files[rec["trace_id"]]).exists():  # e.g. a run still being copied
            missing += 1
            continue
        with np.load(run / "capture" / files[rec["trace_id"]]) as z:
            if list(z["cut_pos"]) != rec["pos"]:
                print(f"skip {rec['trace_id']}: captured cuts differ from branched cuts")
                continue
            states[rec["trace_id"]] = z["cut_states"]
            token_stats[rec["trace_id"]] = {"entropy": z["entropy"].astype(np.float32),
                                            "surprisal": z["surprisal"].astype(np.float32)}
            token_states[rec["trace_id"]] = {"pos": z["token_pos"], "layers": z["token_layers"],
                                             "states": z["token_states"]}
    if missing:
        print(f"analyze: {missing} captured traces have no state file here; they are left out of the probes")
    return states, token_stats, token_states


def window_states(records: list[dict], token_states: dict, cut_states: np.ndarray, tokens: int = 64) -> np.ndarray:
    """Mean captured token state over the ``tokens`` before each cut (middle layer, every few tokens).

    Falls back to the cut state at the middle layer where no token state was captured in the window.
    """
    mid = cut_states.shape[1] // 2
    out, i = [], 0
    for r in records:
        t = token_states[r["trace_id"]]
        pos, st = t["pos"], t["states"][:, 0].astype(np.float32)
        for p in r["pos"]:
            m = (pos <= p) & (pos > p - tokens)
            out.append(st[m].mean(0) if m.any() else cut_states[i, mid].astype(np.float32))
            i += 1
    return np.array(out)


def cut_rows(rec: dict, stats: dict | None) -> list[dict[str, Any]]:
    """Per-cut targets and text-side features for the probes."""
    gold = rec["gold_class"]
    rows = []
    for c, pos in enumerate(rec["pos"]):
        forced = np.array(rec["forced_dist"][c])
        ent = stats["entropy"] if stats else np.zeros(1)
        rows.append({
            "item_id": rec["item_id"], "trace_id": rec["trace_id"], "cut": c, "pos": pos,
            # Analysis subsets only, never features: they need the trace's final answer.
            "mention": float(rec["mention"][c]),
            # Written by the next cut: the answer is about to appear (diagnostic only, not a feature).
            "next_mention": float(rec["mention"][min(c + 1, len(rec["pos"]) - 1)]),
            "forced_agree": float(forced.max()) if forced.size else 0.0,  # largest share among forced answers
            "forced_entropy": entropy_bits(forced),
            "tok_entropy_recent": float(ent[max(0, pos - 32):pos].mean()) if pos else 0.0,
            "tok_entropy_mean": float(ent[:pos].mean()) if pos else 0.0,
            "p_final": rec["p_final"][c],
            # How settled the outcome is, whatever the answer: unlike p_final, it needs no knowledge of how the trace ends.
            "settled": float(max(rec["dist"][c])) if len(rec["dist"][c]) else np.nan,
            "p_gold": rec["p_gold"][c] if gold is not None else np.nan,
            "entropy": rec["entropy"][c],
            "realized": float(rec["correct"]) if rec["correct"] is not None else np.nan,
        })
    return rows


def frac_curve(records: list[dict], key: str, bins: int = 10) -> list[float | None]:
    """Mean of a per-cut series against the fraction of reasoning done; records without the series are skipped."""
    sums, counts = np.zeros(bins), np.zeros(bins)
    for rec in records:
        for pos, value in zip(rec["pos"], rec.get(key, ())):
            if value is None or not np.isfinite(value):
                continue
            b = min(int(pos / max(rec["span_end"], 1) * bins), bins - 1)
            sums[b] += value
            counts[b] += 1
    return [round(float(s / n), 4) if n else None for s, n in zip(sums, counts)]


def describe(values: list[float]) -> dict[str, float] | None:
    v = np.array([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    if not len(v):
        return None
    q1, med, q3 = np.quantile(v, [0.25, 0.5, 0.75])
    return {"n": int(len(v)), "mean": round(float(v.mean()), 4), "median": round(float(med), 4),
            "q1": round(float(q1), 4), "q3": round(float(q3), 4), "share_positive": round(float((v > 0).mean()), 4)}


def by_group(records: list[dict], groups: dict[str, str]) -> dict[str, Any]:
    """Settling, phases and accuracy per item group (for example MATH level)."""
    out = {}
    for g in sorted({groups.get(r["item_id"], "other") for r in records}, key=str):
        rs = [r for r in records if groups.get(r["item_id"], "other") == g]
        total = sum(sum(r["phase_tokens"].values()) for r in rs)
        settled = [r["clocks"]["behavior"]["frac"] for r in rs if r["clocks"]["behavior"]]
        out[str(g)] = {
            "n_traces": len(rs),
            "accuracy": round(float(np.mean([r["correct"] for r in rs if r["correct"] is not None] or [np.nan])), 4),
            "settled_median": round(float(np.median(settled)), 4) if settled else None,
            "never_settled": round(1 - len(settled) / len(rs), 4),
            "mean_tokens": round(float(np.mean([r["span_end"] for r in rs])), 1),
            "phases": {ph: round(sum(r["phase_tokens"][ph] for r in rs) / max(total, 1), 4) for ph in PHASES},
        }
    return out


def summarize(records: list[dict], theta: float) -> dict[str, Any]:
    def frac(rec, clock):
        c = rec["clocks"].get(clock)
        return None if c is None else c["frac"]

    committed = [r for r in records if r["clocks"]["behavior"] is not None]
    clocks = ("behavior", "forced", "text", "latent")
    out: dict[str, Any] = {
        "n_traces": len(records),
        "n_items": len({r["item_id"] for r in records}),
        "accuracy": round(float(np.mean([r["correct"] for r in records if r["correct"] is not None])), 4)
        if any(r["correct"] is not None for r in records) else None,
        "value_at_start": describe([r["p_gold"][0] for r in records]),
        "commit_threshold": theta,
        "clocks": {k: {"defined": round(float(np.mean([r["clocks"].get(k) is not None for r in records])), 4),
                       "frac": describe([frac(r, k) for r in records])} for k in clocks},
        "decided_before_reasoning": round(float(np.mean([r["clocks"]["behavior"] is not None and r["clocks"]["behavior"]["cut"] == 0
                                                          for r in records])), 4),
        "post_commit_share": describe([1 - frac(r, "behavior") for r in committed]),
        "lags": {f"{k}_minus_behavior": describe([frac(r, k) - frac(r, "behavior") for r in committed
                                                  if frac(r, k) is not None]) for k in ("text", "forced", "latent")},
    }

    def phase_shares(rs):
        total = sum(sum(r["phase_tokens"].values()) for r in rs)
        return {ph: round(sum(r["phase_tokens"][ph] for r in rs) / max(total, 1), 4) for ph in PHASES}

    out["phases"] = {"all": phase_shares(records),
                     "correct": phase_shares([r for r in records if r["correct"]]),
                     "incorrect": phase_shares([r for r in records if r["correct"] is False])}
    forks = [f for r in records for f in r["forks"] if f["significant"]]
    tokens = sum(r["span_end"] for r in records)
    out["forks"] = {
        "per_trace": round(len(forks) / max(len(records), 1), 3),
        "per_1k_tokens": round(1000 * len(forks) / max(tokens, 1), 3),
        "traces_with_fork": round(float(np.mean([any(f["significant"] for f in r["forks"]) for r in records])), 4),
        "types": {t: sum(f["type"] == t for f in forks) for t in ("commit", "flip", "unsettle")},
        # How much of a trace's total movement toward its answer happens in its single largest step.
        "largest_step_share": describe([max(abs(f["d_final"]) for f in r["forks"]) / sum(abs(f["d_final"]) for f in r["forks"])
                                        for r in records if r["forks"] and sum(abs(f["d_final"]) for f in r["forks"]) > 0]),
    }
    out["forced_vs_resampled_js"] = frac_curve(
        [{**r, "fjs": [js_bits(np.array(f), np.array(d)) for f, d in zip(r["forced_dist"], r["dist"])]} for r in records], "fjs")
    groups = {"all": records, "correct": [r for r in records if r["correct"]],
              "incorrect": [r for r in records if r["correct"] is False]}
    out["curves"] = {name: {key: frac_curve(rs, key) for key in ("p_final", "p_gold", "entropy")}
                     | ({"latent_p_final": frac_curve(rs, "latent_p_final")} if any("latent_p_final" in r for r in rs) else {})
                     for name, rs in groups.items() if rs}
    out["by_outcome"] = {name: {"behavior_frac": describe([frac(r, "behavior") for r in rs]),
                                "forks_per_trace": round(sum(f["significant"] for r in rs for f in r["forks"]) / max(len(rs), 1), 3)}
                         for name, rs in groups.items() if rs}
    return out


# Each variant changes one analysis choice; the headline numbers should not hinge on any of them.
VARIANTS = {
    "default": {},
    "unfinished futures count as no answer": {"censored": "count"},
    "settled at 70%": {"commit_threshold": 0.7},
    "settled at 90%": {"commit_threshold": 0.9},
    "known at 2 of 4 forced answers": {"known_threshold": 0.5},
    "known at 4 of 4 forced answers": {"known_threshold": 1.0},
}


def robustness(items: list[dict], traces: list[dict], branches: list[dict], cfg: dict) -> dict[str, Any]:
    """Headline numbers under each analysis variant."""
    out = {}
    for name, change in VARIANTS.items():
        c = deep_merge(cfg, {"analysis": change})
        records = analyze_commitment(items, traces, branches, c)["traces"]
        s = summarize(records, float(c["analysis"]["commit_threshold"]))
        med = lambda d: d["median"] if d else None  # noqa: E731
        out[name] = {"change": change, "decided_before_reasoning": s["decided_before_reasoning"],
                     "never_settled": round(1 - s["clocks"]["behavior"]["defined"], 4),
                     "post_commit_share": med(s["post_commit_share"]), "text_lag": med(s["lags"]["text_minus_behavior"]),
                     "forced_lag": med(s["lags"]["forced_minus_behavior"]), "phases": s["phases"]["all"],
                     "forks_per_trace": s["forks"]["per_trace"]}
    return out


def analyze(run: str | Path) -> dict[str, Any]:
    run = Path(run)
    cfg = load_config(run)
    a = cfg["analysis"]
    items = read_jsonl(run / "dataset.jsonl")
    traces = list(iter_parts(run / "traces"))
    # Keep one row per cut: shards resumed under a changed selection can branch the same trace twice.
    branches = list({(r["trace_id"], r["cut"]): r for r in iter_parts(run / "branches")}.values())
    print(f"analyze: {len(traces)} traces, {len(branches)} cuts")
    if not traces or not branches:
        raise SystemExit(f"analyze: {run} has no {'traces' if not traces else 'branches'} yet; run or copy those stages first")
    com = analyze_commitment(items, traces, branches, cfg)
    records = com["traces"]

    states, token_stats, token_states = load_capture(run, records)
    probes, dynamics = None, None
    captured = [r for r in records if r["trace_id"] in states]
    if len({r["item_id"] for r in captured}) >= 4:
        from trajelysis.analysis.probes import run_probes

        rows = [row for r in captured for row in cut_rows(r, token_stats[r["trace_id"]])]
        x = np.concatenate([states[r["trace_id"]] for r in captured])
        probes = run_probes(rows, x, cfg, captured[0]["samples"], window_states(captured, token_states, x))
        offset = 0
        for r in captured:
            n = len(r["pos"])
            for key in ("p_final", "p_gold"):
                r[f"latent_{key}"] = np.round(np.clip(probes["predictions"][key][offset:offset + n], 0, 1), 4).tolist()
                r[f"text_{key}"] = np.round(np.clip(probes["text_predictions"][key][offset:offset + n], 0, 1), 4).tolist()
            latent = stable_from(r["latent_p_final"], float(a["commit_threshold"]))
            r["clocks"]["latent"] = None if latent is None else {
                "cut": latent, "pos": r["pos"][latent], "frac": round(r["pos"][latent] / max(r["span_end"], 1), 4)}
            offset += n
        forecasts = {r["trace_id"]: np.array(r["latent_p_final"]) for r in captured}
        dynamics = score_signals(transitions(captured, states, token_stats, forecasts, probes["best_layer"]["p_final"]))
        probes.pop("predictions"), probes.pop("text_predictions")

    summary = summarize(records, float(a["commit_threshold"]))
    key = a["group_by"]
    groups = {it["id"]: it.get("meta", {}).get(key, it["id"].split("_")[0]) for it in items}
    summary["groups"] = {"key": key, "values": by_group(records, groups)}
    # Model-intrinsic difficulty: how often the model solves the item from scratch.
    prior = {}
    for r in records:
        prior.setdefault(r["item_id"], []).append(r["p_gold"][0])
    bins = {it: ("solved <50%" if np.nanmean(v) < 0.5 else "solved 50-90%" if np.nanmean(v) < 0.9 else "solved >90%")
            for it, v in prior.items() if np.isfinite(np.nanmean(v))}
    summary["by_prior"] = by_group(records, bins)
    summary["robustness"] = robustness(items, traces, branches, cfg)
    out = run / "analysis"
    write_json(out / "commitment.json", com)
    write_json(out / "summary.json", summary, indent=2)
    if probes:
        write_json(out / "probes.json", probes, indent=2)
    if dynamics:
        write_json(out / "dynamics.json", dynamics, indent=2)

    from trajelysis.analysis.bundle import write_bundle

    write_bundle(run, cfg, items, traces, branches, com, summary, probes, dynamics, token_stats, token_states)
    print(f"analyze: wrote {out}")
    return summary
