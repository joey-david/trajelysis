"""Commitment curves, decision clocks and forks from resampled continuations.

For a trace with final answer ``a`` and a cut ``c`` (a prefix of its
reasoning), the S continuations sampled from that prefix give an outcome
distribution ``o_c`` over answer classes. From it:

``p_final[c]``  share of continuations that reach ``a`` (commitment)
``p_gold[c]``   share that reach the gold answer (a Monte-Carlo value)
``entropy[c]``  entropy of ``o_c`` in bits

Clocks give the first cut from which a signal stays committed to ``a``:
behaviour (``p_final``), forced answering (``forced_final``) and text (the
answer is first written as a result). A fork is a pair of adjacent cuts
whose outcome distributions differ beyond sampling noise.

The text clock is the first cut whose prefix declares the final answer as the
answer; ``computed`` is looser: the value first appears as a result.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

import numpy as np

from trajelysis.answers import NO_ANSWER, canonical, group_answers


def entropy_bits(p: np.ndarray) -> float:
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def js_bits(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence in bits (0 to 1)."""
    m = (p + q) / 2
    return entropy_bits(m) - (entropy_bits(p) + entropy_bits(q)) / 2


def js_pvalue(a: np.ndarray, b: np.ndarray, rng: np.random.Generator, draws: int = 2000) -> float:
    """Permutation test: are two label samples drawn from one distribution?"""
    if len(a) == 0 or len(b) == 0:
        return 1.0
    k = int(max(a.max(), b.max())) + 1
    pooled = np.concatenate([a, b])
    observed = js_bits(np.bincount(a, minlength=k) / len(a), np.bincount(b, minlength=k) / len(b))
    if observed == 0:
        return 1.0
    onehot = np.eye(k)[pooled]  # [2S, K]
    perms = rng.permuted(np.tile(np.arange(len(pooled)), (draws, 1)), axis=1)
    pa = onehot[perms[:, : len(a)]].mean(1)
    pb = onehot[perms[:, len(a) :]].mean(1)
    m = (pa + pb) / 2

    def h(x):
        with np.errstate(divide="ignore", invalid="ignore"):
            return -np.nansum(np.where(x > 0, x * np.log2(x), 0.0), axis=1)

    null = h(m) - (h(pa) + h(pb)) / 2
    return float((1 + (null >= observed - 1e-12).sum()) / (1 + draws))


PHASES = ("undecided", "tentative", "computing", "performative")


def phase(settled: bool, known: bool) -> str:
    """Name what a stretch of reasoning is doing.

    settled: resampled futures already converge on the final answer.
    known:   forced to answer now, the model already gives it.
    """
    return {(False, False): "undecided", (False, True): "tentative",
            (True, False): "computing", (True, True): "performative"}[(settled, known)]


def stable_from(series: list[float], threshold: float) -> int | None:
    """First index from which ``series`` stays at or above ``threshold``."""
    first = None
    for i, value in enumerate(series):
        if value >= threshold:
            if first is None:
                first = i
        else:
            first = None
    return first


def written_as_result(prefix: str, answers: list[str]) -> bool:
    """Whether the prefix states one of ``answers`` as a result (``= a``, ``is a``, ``\\boxed{a}``)."""
    for answer in answers:
        if not answer or answer == NO_ANSWER:
            continue
        pattern = r"(?:=|\bis\b|\bbe\b|\bequals\b|\\boxed\{|:)\s*\$?\s*\(?" + re.escape(answer) + r"(?![\w.]*\d)"
        if re.search(pattern, prefix):
            return True
    return False


def finished_answers(row: dict) -> list[str | None]:
    """Answers of continuations that ended on their own; a truncated one has none."""
    return [a if f == "stop" else None for a, f in zip(row["answers"], row["finish"])]


def declared_as_answer(prefix: str, answers: list[str]) -> bool:
    """Whether the prefix declares one of ``answers`` as the answer ("the answer is a", ``\\boxed{a}``)."""
    for answer in answers:
        if not answer or answer == NO_ANSWER:
            continue
        pattern = (r"(?:answer\s+(?:is|should be|would be|must be|=|:)|\\boxed\{|final answer[^\n]{0,20}?)\s*\$?\s*\(?"
                   + re.escape(answer) + r"(?![\w.]*\d)")
        if re.search(pattern, prefix, re.I):
            return True
    return False


def item_classes(item: dict, traces: list[dict], branches: list[dict], kind: str) -> dict[str, Any]:
    pool = [t["answer"] for t in traces]
    for row in branches:
        pool += finished_answers(row) + row["forced"]
    return group_answers(pool, item.get("gold_answer"), kind)


def analyze_trace(trace: dict, rows: list[dict], classes: dict, cfg: dict, rng: np.random.Generator) -> dict[str, Any]:
    kind = cfg["task"]["answer"]
    a = cfg["analysis"]
    index, n_classes = classes["index"], len(classes["classes"])
    cls = lambda raw: index[canonical(raw, kind)]  # noqa: E731
    final, gold = cls(trace["answer"]), classes["gold"]
    rows = sorted(rows, key=lambda r: r["cut"])
    span_end = trace["think_end"] if trace["think_end"] is not None else len(trace["token_ids"])

    # Continuations that ran out of budget gave no answer; they are censored, not
    # a vote for some other answer, so distributions condition on answering.
    keep = lambda raw: raw is not None or a.get("censored", "exclude") == "count"  # noqa: E731
    labels = [np.array([cls(x) for x in finished_answers(r) if keep(x)], dtype=int) for r in rows]
    forced = [np.array([cls(x) for x in r["forced"] if keep(x)], dtype=int) for r in rows]
    dist = np.stack([np.bincount(lab, minlength=n_classes) / max(len(lab), 1) for lab in labels])
    fdist = np.stack([np.bincount(lab, minlength=n_classes) / max(len(lab), 1) for lab in forced])

    p_final = dist[:, final]
    p_gold = dist[:, gold] if gold is not None else np.full(len(rows), np.nan)
    finals = [trace["answer"], classes["classes"][final]]
    mention = [written_as_result(trace["text"][: r["char"]], finals) for r in rows]
    declared = [declared_as_answer(trace["text"][: r["char"]], finals) for r in rows]

    forks = []
    for c in range(len(rows) - 1):
        js = js_bits(dist[c], dist[c + 1])
        p = js_pvalue(labels[c], labels[c + 1], rng) if js > 0 else 1.0
        top0, top1 = int(dist[c].argmax()), int(dist[c + 1].argmax())
        dh = entropy_bits(dist[c + 1]) - entropy_bits(dist[c])
        kind_ = "flip" if top0 != top1 else ("commit" if dh < 0 else "unsettle")
        forks.append({
            "from": c, "js": round(js, 4), "p": round(p, 4), "type": kind_,
            "significant": bool(js >= a["fork_js"] and p <= a["fork_alpha"]),
            "d_final": round(float(p_final[c + 1] - p_final[c]), 4),
        })

    theta = float(a["commit_threshold"])
    pos = [r["pos"] for r in rows]
    phases = [phase(p_final[c] >= theta, fdist[c, final] >= a["known_threshold"]) for c in range(len(rows))]
    # Tokens between cut c and c + 1 belong to the phase measured at cut c.
    lengths = np.diff(pos + [span_end])
    phase_tokens = {name: int(lengths[[ph == name for ph in phases]].sum()) for name in PHASES}
    clocks = {
        "behavior": stable_from(list(p_final), theta),
        "forced": stable_from(list(fdist[:, final]), float(a["known_threshold"])),
        "text": next((c for c, d in enumerate(declared) if d), None),
        "computed": next((c for c, m in enumerate(mention) if m), None),
    }
    return {
        "trace_id": trace["trace_id"],
        "item_id": trace["item_id"],
        "final_class": final,
        "gold_class": gold,
        "correct": None if gold is None else bool(final == gold),
        "n_tokens": len(trace["token_ids"]),
        "span_end": span_end,
        "pos": pos,
        "char": [r["char"] for r in rows],
        "dist": np.round(dist, 4).tolist(),
        "forced_dist": np.round(fdist, 4).tolist(),
        "p_final": np.round(p_final, 4).tolist(),
        "p_gold": np.round(p_gold, 4).tolist(),
        "entropy": [round(entropy_bits(d), 4) for d in dist],
        "mention": mention,
        "declared": declared,
        "no_answer": [round(float(np.mean([x is None for x in finished_answers(r)])), 4) for r in rows],
        "samples": len(rows[0]["answers"]) if rows else 0,
        "forks": forks,
        "phases": phases,
        "phase_tokens": phase_tokens,
        "clocks": {k: (None if v is None else {"cut": v, "pos": pos[v], "frac": round(pos[v] / max(span_end, 1), 4)})
                   for k, v in clocks.items()},
    }


def analyze_commitment(items: list[dict], traces: list[dict], branches: list[dict], cfg: dict) -> dict[str, Any]:
    """Per-item answer classes and per-trace commitment records."""
    rng = np.random.default_rng(int(cfg["analysis"]["seed"]))
    by_item_traces, by_item_rows, by_trace = defaultdict(list), defaultdict(list), defaultdict(list)
    for t in traces:
        by_item_traces[t["item_id"]].append(t)
    for r in branches:
        by_item_rows[r["item_id"]].append(r)
        by_trace[r["trace_id"]].append(r)

    classes, records = {}, []
    for item in items:
        if item["id"] not in by_item_rows:
            continue
        classes[item["id"]] = item_classes(item, by_item_traces[item["id"]], by_item_rows[item["id"]], cfg["task"]["answer"])
        for t in by_item_traces[item["id"]]:
            if by_trace.get(t["trace_id"]):
                records.append(analyze_trace(t, by_trace[t["trace_id"]], classes[item["id"]], cfg, rng))
    return {"classes": classes, "traces": records}
