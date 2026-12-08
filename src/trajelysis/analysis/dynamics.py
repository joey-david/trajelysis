"""Do hidden-state dynamics mark the forks found by resampling?

For each pair of adjacent cuts we compare candidate signals with the
Jensen-Shannon distance between their outcome distributions: how far the
hidden state moved, how far the probe's forecast jumped, and the token
entropy and surprisal of the text in between (the usual "forking token"
cues). Longer segments move more on every signal, so AUROC is also
reported within segment-length quintiles.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1]) if len(a) > 2 else float("nan")


def auroc(label: np.ndarray, score: np.ndarray) -> float:
    return float(roc_auc_score(label, score)) if 0 < label.sum() < len(label) else float("nan")


def length_matched_auroc(label: np.ndarray, score: np.ndarray, length: np.ndarray, bins: int = 5) -> float:
    edges = np.quantile(length, np.linspace(0, 1, bins + 1)[1:-1])
    which = np.digitize(length, edges)
    values, weights = [], []
    for b in range(bins):
        m = which == b
        value = auroc(label[m], score[m])
        if np.isfinite(value):
            values.append(value)
            weights.append(m.sum())
    return float(np.average(values, weights=weights)) if values else float("nan")


def transitions(records: list[dict], states: dict[str, np.ndarray], token_stats: dict[str, dict],
                forecasts: dict[str, np.ndarray], layer: int) -> list[dict[str, Any]]:
    """One row per adjacent-cut pair with the fork label and every signal."""
    out = []
    for rec in records:
        h = states[rec["trace_id"]][:, layer].astype(np.float32)
        ent, sur = token_stats[rec["trace_id"]]["entropy"], token_stats[rec["trace_id"]]["surprisal"]
        f = forecasts[rec["trace_id"]]
        for fork in rec["forks"]:
            c = fork["from"]
            a, b = rec["pos"][c], rec["pos"][c + 1]
            seg = slice(a, max(b, a + 1))
            out.append({
                "trace_id": rec["trace_id"],
                "from": c,
                "js": fork["js"],
                "fork": fork["significant"],
                "length": b - a,
                "latent_step": float(np.linalg.norm(h[c + 1] - h[c]) / (np.linalg.norm(h[c]) + 1e-6)),
                "latent_turn": float(1 - h[c] @ h[c + 1] / (np.linalg.norm(h[c]) * np.linalg.norm(h[c + 1]) + 1e-6)),
                "forecast_jump": float(abs(f[c + 1] - f[c])),
                "entropy_max": float(np.max(ent[seg])) if b > a else 0.0,
                "entropy_mean": float(np.mean(ent[seg])) if b > a else 0.0,
                "surprisal_max": float(np.max(sur[seg])) if b > a else 0.0,
            })
    return out


SIGNALS = ("forecast_jump", "latent_step", "latent_turn", "entropy_max", "entropy_mean", "surprisal_max", "length")


def score_signals(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {}
    js = np.array([r["js"] for r in rows])
    label = np.array([r["fork"] for r in rows], dtype=int)
    length = np.array([r["length"] for r in rows], dtype=float)
    result = {"n_transitions": len(rows), "n_forks": int(label.sum()), "signals": {}}
    for name in SIGNALS:
        s = np.array([r[name] for r in rows], dtype=float)
        result["signals"][name] = {
            "spearman_js": round(spearman(s, js), 4),
            "auroc": round(auroc(label, s), 4),
            "auroc_length_matched": round(length_matched_auroc(label, s, length), 4),
        }
    # Within a trace, does the strongest signal point at the strongest fork?
    hits, chance = {name: [] for name in SIGNALS}, []
    by_trace: dict[str, list[dict]] = {}
    for r in rows:
        by_trace.setdefault(r["trace_id"], []).append(r)
    for group in by_trace.values():
        if len(group) < 2 or max(r["js"] for r in group) < 0.1:
            continue
        top = int(np.argmax([r["js"] for r in group]))
        chance.append(1 / len(group))
        for name in SIGNALS:
            hits[name].append(int(np.argmax([r[name] for r in group]) == top))
    result["top1"] = {name: round(float(np.mean(v)), 4) for name, v in hits.items() if v}
    result["top1_chance"] = round(float(np.mean(chance)), 4) if chance else float("nan")
    return result
