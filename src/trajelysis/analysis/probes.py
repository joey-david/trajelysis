"""Linear probes that read the behaviour clock out of hidden states.

At every cut and layer a ridge probe on the residual stream predicts the
resampled targets (``p_final``, ``p_gold``, entropy). Predictions are
out-of-fold with folds grouped by item, so no problem is seen in training
and testing. Two comparisons sharpen what the probe means:

* baselines on the same folds that use only what a monitor has at the cut:
  position and token entropy, or the agreement of forced answers;
* a probe trained the usual way, on the realised correctness of the trace,
  scored against the resampled value it is meant to estimate.

Settledness is scored by AUROC within problems as well as pooled, so a probe
gets no credit for knowing which problems are easy.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

ALPHAS = np.logspace(-1, 5, 13)
TARGETS = ("p_final", "p_gold", "entropy", "realized")
MOVING = 0.25  # a trace "moves" when its target spans at least this range


def oof_predict(x: np.ndarray, y: np.ndarray, groups: np.ndarray, folds: int, pca_dim: int | None,
                train_mask: np.ndarray | None = None) -> np.ndarray:
    """Out-of-fold ridge predictions for every column of ``y``.

    ``train_mask`` drops rows from training (to subsample) but every row is
    still predicted.
    """
    pred = np.zeros_like(y, dtype=np.float64)
    for train, test in GroupKFold(n_splits=folds).split(x, y, groups):
        if train_mask is not None:
            train = train[train_mask[train]]
        scaler = StandardScaler().fit(x[train])
        z_train = scaler.transform(x[train])
        # Optional PCA speeds up wide layers, but can drop low-variance directions that carry the signal.
        k = min(pca_dim or x.shape[1], len(train) - 1, x.shape[1])
        pca = PCA(n_components=k, random_state=0).fit(z_train) if k < x.shape[1] else None
        if pca is not None:
            z_train = pca.transform(z_train)
        z_test = scaler.transform(x[test])
        if pca is not None:
            z_test = pca.transform(z_test)
        ridge = RidgeCV(alphas=ALPHAS, alpha_per_target=True).fit(z_train, y[train])
        pred[test] = ridge.predict(z_test).reshape(len(test), -1)
    return pred


def r2(y: np.ndarray, p: np.ndarray) -> float:
    ok = np.isfinite(y)
    y, p = y[ok], p[ok]
    sst = ((y - y.mean()) ** 2).sum()
    return float(1 - ((y - p) ** 2).sum() / sst) if sst > 0 else float("nan")


def within(v: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Subtract each group's mean: keeps only change within a trace or item."""
    out = v.astype(np.float64).copy()
    for g in np.unique(groups):
        m = groups == g
        out[m] -= np.nanmean(v[m])
    return out


def noise_ceiling(p: np.ndarray, samples: int, groups: np.ndarray | None = None) -> float:
    """Best R² any predictor can reach against a binomial estimate from ``samples`` draws."""
    noise = np.nanmean(p * (1 - p) / max(samples - 1, 1))
    y = p if groups is None else within(p, groups)
    var = np.nanvar(y)
    return float(1 - noise / var) if var > 0 else float("nan")


def ceilings(y: np.ndarray, traces: np.ndarray, samples: int) -> dict[str, float]:
    """Noise ceilings matching each R² in ``scores``."""
    moving = np.isin(traces, [t for t in np.unique(traces) if np.ptp(np.nan_to_num(y[traces == t])) >= MOVING])
    return {"r2": round(noise_ceiling(y, samples), 4), "r2_within": round(noise_ceiling(y, samples, traces), 4),
            "r2_within_moving": round(noise_ceiling(y[moving], samples, traces[moving]), 4) if moving.any() else float("nan")}


def problem_aucs(hit: np.ndarray, p: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """``[problems, 2]``: AUROC inside each problem and its number of hit/miss pairs (one-class problems skipped)."""
    out = []
    for g in np.unique(groups):
        m = groups == g
        pairs = int(hit[m].sum() * (~hit[m]).sum())
        if pairs:
            out.append((roc_auc_score(hit[m], p[m]), pairs))
    return np.array(out, dtype=np.float64).reshape(-1, 2)


def within_auc(hit: np.ndarray, p: np.ndarray, groups: np.ndarray) -> float:
    """AUROC comparing only cuts of the same problem, so knowing which problems are hard earns nothing.

    Pooled AUROC under problem-grouped folds also rewards that, and can sink below chance for weak
    features, because each fold's intercept is the mean of the other problems.
    """
    a = problem_aucs(hit, p, groups)
    return float(np.average(a[:, 0], weights=a[:, 1])) if len(a) else float("nan")


def auc_gain(hit: np.ndarray, a: np.ndarray, b: np.ndarray, groups: np.ndarray, draws: int = 1000, seed: int = 0) -> dict:
    """AUROC of ``a`` minus AUROC of ``b`` for ``hit``, pooled and within problems, with 95% intervals from resampling problems."""
    rng = np.random.default_rng(seed)
    ids = np.unique(groups)
    rows = {g: np.flatnonzero(groups == g) for g in ids}
    diffs = []
    for _ in range(draws):
        idx = np.concatenate([rows[g] for g in rng.choice(ids, len(ids))])
        if 0 < hit[idx].sum() < len(idx):
            diffs.append(roc_auc_score(hit[idx], a[idx]) - roc_auc_score(hit[idx], b[idx]))
    if not diffs or not 0 < hit.sum() < len(hit):
        return {"gain": float("nan"), "low": float("nan"), "high": float("nan")}
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    gain = roc_auc_score(hit, a) - roc_auc_score(hit, b)
    out = {"gain": round(float(gain), 4), "low": round(float(lo), 4), "high": round(float(hi), 4)}
    pa, pb = problem_aucs(hit, a, groups), problem_aucs(hit, b, groups)  # same problems, same weights
    if len(pa):
        d, w = pa[:, 0] - pb[:, 0], pa[:, 1]
        boot = [np.average(d[i], weights=w[i]) for i in (rng.integers(0, len(d), len(d)) for _ in range(draws))]
        lo, hi = np.percentile(boot, [2.5, 97.5])
        out["within"] = {"gain": round(float(np.average(d, weights=w)), 4), "low": round(float(lo), 4), "high": round(float(hi), 4)}
    return out


def scores(y: np.ndarray, p: np.ndarray, traces: np.ndarray, theta: float | None = None,
           groups: np.ndarray | None = None) -> dict[str, float]:
    """R², correlation and within-trace R²; with ``theta``, AUROC for telling ``y >= theta`` apart,
    pooled and (given problem ``groups``) within problems."""
    ok = np.isfinite(y)
    out = {
        "r2": round(r2(y, p), 4),
        "r": round(float(np.corrcoef(y[ok], p[ok])[0, 1]), 4) if ok.sum() > 2 and y[ok].std() > 0 else float("nan"),
        "r2_within": round(r2(within(y, traces), within(p, traces)), 4),
    }
    # Most traces may sit at one value throughout; score tracking only on traces whose target moves.
    moving = np.isin(traces, [t for t in np.unique(traces) if np.ptp(np.nan_to_num(y[traces == t])) >= MOVING])
    out["n_moving"] = int(len(np.unique(traces[moving])))
    out["r2_within_moving"] = round(r2(within(y[moving], traces[moving]), within(p[moving], traces[moving])), 4) \
        if moving.any() else float("nan")
    if theta is not None:
        hit = y[ok] >= theta
        out["auc"] = round(float(roc_auc_score(hit, p[ok])), 4) if 0 < hit.sum() < len(hit) else float("nan")
        if groups is not None:
            out["auc_within"] = round(within_auc(hit, p[ok], groups[ok]), 4)
    return out


# Baselines use only what a monitor has at the cut: not the trace's length, final answer or reference answer.
def text_features(rows: list[dict[str, Any]]) -> np.ndarray:
    """What the trace shows at no extra cost: position and token entropy."""
    return np.array([[np.log1p(r["pos"]), r["tok_entropy_recent"], r["tok_entropy_mean"]] for r in rows])


def forced_features(rows: list[dict[str, Any]]) -> np.ndarray:
    """How much forced answers agree, which costs extra generation at every cut."""
    return np.array([[r["forced_agree"], r["forced_entropy"]] for r in rows])


def run_probes(rows: list[dict[str, Any]], states: np.ndarray, cfg: dict[str, Any], samples: int,
               window: np.ndarray | None = None) -> dict[str, Any]:
    """Fit probes at every layer; return per-layer scores and best-layer predictions.

    ``rows`` holds one dict per (trace, cut); ``states`` is ``[rows, layers, hidden]``; ``window``,
    if given, is ``[rows, hidden]``: the mean state over the tokens just before each cut.
    """
    a = cfg["analysis"]
    folds, pca_dim = int(a["probe_folds"]), a["probe_pca"]
    theta = {"p_final": float(a["commit_threshold"]), "p_gold": 0.5}  # AUROC: settled cut; likely-correct prefix
    items = np.array([r["item_id"] for r in rows])
    traces = np.array([r["trace_id"] for r in rows])
    folds = min(folds, len(np.unique(items)))
    y = np.array([[r[t] for t in TARGETS] for r in rows], dtype=np.float64)
    has_gold = np.isfinite(y[:, 1])
    y_fit = np.where(np.isfinite(y), y, np.nanmean(y, axis=0))

    layers = []
    preds = []
    for layer in range(states.shape[1]):
        pred = oof_predict(states[:, layer].astype(np.float32), y_fit, items, folds, pca_dim)
        preds.append(pred)
        entry = {"layer": layer}
        for j, t in enumerate(TARGETS[:3]):
            entry[t] = scores(y[:, j], pred[:, j], traces, theta.get(t), items)
        # The usual probe: trained on realised correctness, judged against the resampled value.
        entry["realized_vs_value"] = scores(y[has_gold, 1], pred[has_gold, 3], traces[has_gold], theta["p_gold"], items[has_gold])
        entry["realized_auc"] = round(float(roc_auc_score(y[has_gold, 3], pred[has_gold, 3])), 4) \
            if len(np.unique(y[has_gold, 3])) == 2 else float("nan")
        layers.append(entry)

    def quality(e, t):
        # Within-problem AUROC is bounded, stable when most traces never move, and blind to problem difficulty;
        # entropy has no threshold, so use R².
        v = e[t].get("auc_within", float("nan")) if t in theta else e[t]["r2_within_moving"]
        return np.nan_to_num(v, nan=-9)

    best = {t: max(layers, key=lambda e: quality(e, t))["layer"] for t in TARGETS[:3]}
    text = text_features(rows)
    text_pred = oof_predict(text, y_fit, items, folds, pca_dim=text.shape[1])
    forced_pred = oof_predict(forced_features(rows), y_fit, items, folds, pca_dim=None)
    window_pred = None if window is None else oof_predict(window.astype(np.float32), y_fit, items, folds, pca_dim)
    combined, both_pred = {}, {}
    for j, t in enumerate(TARGETS[:3]):
        layer = best[t]
        # Stack rather than concatenate: three text columns among thousands of hidden ones are lost to PCA and the
        # ridge penalty, so the hidden-state probes' out-of-fold forecasts join the text features in a small ridge.
        hidden = [preds[layer][:, [j]]] + ([] if window_pred is None else [window_pred[:, [j]]])
        both_pred[t] = oof_predict(np.concatenate([text, *hidden], axis=1), y_fit[:, [j]], items, folds, pca_dim=None)[:, 0]
        combined[t] = {"layer": layer, "text": scores(y[:, j], text_pred[:, j], traces, theta.get(t), items),
                       "forced": scores(y[:, j], forced_pred[:, j], traces, theta.get(t), items),
                       "latent": layers[layer][t], "text+latent": scores(y[:, j], both_pred[t], traces, theta.get(t), items)}
        if window_pred is not None:
            combined[t]["window"] = scores(y[:, j], window_pred[:, j], traces, theta.get(t), items)

    # Imminent-emission control: only cuts where the answer is neither written nor written next.
    silent = np.array([not r["mention"] and not r["next_mention"] for r in rows])
    for j, t in enumerate(TARGETS[:2]):
        layer = best[t]
        combined[t]["silent"] = {"n": int(silent.sum())}
        for subset, mask in (("all", np.ones(len(rows), bool)), ("silent", silent)):
            out = combined[t] if subset == "all" else combined[t]["silent"]
            hit = y[mask, j] >= theta[t]
            if subset == "silent":
                out["text"] = scores(y[mask, j], text_pred[mask, j], traces[mask], theta[t], items[mask])
                out["forced"] = scores(y[mask, j], forced_pred[mask, j], traces[mask], theta[t], items[mask])
                out["latent"] = scores(y[mask, j], preds[layer][mask, j], traces[mask], theta[t], items[mask])
                if window_pred is not None:
                    out["window"] = scores(y[mask, j], window_pred[mask, j], traces[mask], theta[t], items[mask])
                out["text+latent"] = scores(y[mask, j], both_pred[t][mask], traces[mask], theta[t], items[mask])
            # The probe's best input against what the trace shows for free, and against forced answers.
            best_latent = preds[layer][mask, j] if window_pred is None else window_pred[mask, j]
            out["latent_minus_text"] = auc_gain(hit, best_latent, text_pred[mask, j], items[mask])
            out["latent_minus_forced"] = auc_gain(hit, best_latent, forced_pred[mask, j], items[mask])
            # What hidden states add to position and entropy, rather than what they replace.
            out["both_minus_text"] = auc_gain(hit, both_pred[t][mask], text_pred[mask, j], items[mask])

    # Settledness, the question one forward pass can pose: is the outcome fixed, whatever it is?
    # Same inputs as above; the hidden-state probe uses the commitment probe's layer.
    s_y = np.array([r["settled"] for r in rows], dtype=np.float64)
    s_ok = np.isfinite(s_y)
    s_fit = np.where(s_ok, s_y, np.nanmean(s_y))[:, None]
    s_pred = {"text": oof_predict(text, s_fit, items, folds, pca_dim=text.shape[1])[:, 0],
              "forced": oof_predict(forced_features(rows), s_fit, items, folds, pca_dim=None)[:, 0],
              "latent": oof_predict(states[:, best["p_final"]].astype(np.float32), s_fit, items, folds, pca_dim)[:, 0]}
    if window is not None:
        s_pred["window"] = oof_predict(window.astype(np.float32), s_fit, items, folds, pca_dim)[:, 0]
    hidden = np.column_stack([s_pred[k] for k in ("latent", "window") if k in s_pred])
    s_pred["text+latent"] = oof_predict(np.concatenate([text, hidden], axis=1), s_fit, items, folds, pca_dim=None)[:, 0]
    combined["settled"] = {"layer": best["p_final"], "silent": {"n": int((silent & s_ok).sum())}}
    for subset, mask in (("all", s_ok), ("silent", silent & s_ok)):
        out = combined["settled"] if subset == "all" else combined["settled"]["silent"]
        for kind, pred in s_pred.items():
            out[kind] = scores(s_y[mask], pred[mask], traces[mask], theta["p_final"], items[mask])
        best_latent = s_pred.get("window", s_pred["latent"])[mask]
        hit = s_y[mask] >= theta["p_final"]
        out["latent_minus_text"] = auc_gain(hit, best_latent, s_pred["text"][mask], items[mask])
        out["latent_minus_forced"] = auc_gain(hit, best_latent, s_pred["forced"][mask], items[mask])
        out["both_minus_text"] = auc_gain(hit, s_pred["text+latent"][mask], s_pred["text"][mask], items[mask])

    # Label efficiency: resampled soft labels vs realised hard labels with fewer training items.
    layer = best["p_gold"]
    efficiency = []
    rng = np.random.default_rng(int(a["seed"]))
    unique_items = np.unique(items)
    for share in (0.1, 0.25, 0.5, 1.0):
        keep = set(rng.choice(unique_items, max(2, int(share * len(unique_items))), replace=False))
        mask = np.array([i in keep for i in items])
        pred = oof_predict(states[:, layer].astype(np.float32), y_fit[:, [1, 3]], items, folds, pca_dim, mask)
        efficiency.append({"share": share, "soft": scores(y[has_gold, 1], pred[has_gold, 0], traces[has_gold], theta["p_gold"], items[has_gold]),
                           "hard": scores(y[has_gold, 1], pred[has_gold, 1], traces[has_gold], theta["p_gold"], items[has_gold])})

    return {
        "layers": layers,
        "best_layer": best,
        "ceiling": {t: ceilings(y[:, j], traces, samples) for j, t in enumerate(TARGETS[:2])},
        "baselines": combined,
        "label_efficiency": efficiency,
        "predictions": {t: preds[best[t]][:, j] for j, t in enumerate(TARGETS[:3])},
        "text_predictions": {t: text_pred[:, j] for j, t in enumerate(TARGETS[:3])},
    }
