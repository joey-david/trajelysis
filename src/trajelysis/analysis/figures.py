"""Paper figures from one or more analysed runs (``trajelysis figures RUN [RUN ...]``).

Every figure overlays the given runs, so comparing models is one command.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from trajelysis.config import load_config
from trajelysis.io import read_json

INK, INK2, RULE = "#17202b", "#4e5967", "#dce1e7"
RUN_COLORS = ["#13795b", "#d2551e", "#6a4bc4", "#1c7fa6", "#c28a12", "#b83d73"]
CLOCKS = [("behavior", "Settled", "-"), ("text", "Written", "--"), ("forced", "Forced", ":"), ("latent", "Predicted", "-.")]
CLOCK_COLORS = {"behavior": "#17202b", "text": "#c28a12", "forced": "#1c7fa6", "latent": "#6a4bc4"}  # as in the viewer
SIGNALS = {
    "forecast_jump": "Probe forecast jump",
    "latent_step": "Hidden-state step",
    "latent_turn": "Hidden-state turn",
    "entropy_max": "Peak token entropy",
    "entropy_mean": "Mean token entropy",
    "surprisal_max": "Peak surprisal",
    "length": "Segment length",
}


def style():
    import matplotlib as mpl

    mpl.rcParams.update({
        "font.family": "sans-serif", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": RULE,
        "grid.linewidth": 0.6, "xtick.color": INK2, "ytick.color": INK2, "legend.frameon": False,
        "figure.dpi": 150, "savefig.bbox": "tight", "lines.linewidth": 1.8,
    })


def load(run: Path) -> dict:
    a = run / "analysis"
    model = load_config(run)["model"]
    return {"name": model.get("label") or model["name"].split("/")[-1], "summary": read_json(a / "summary.json"),
            "probes": read_json(a / "probes.json"), "dynamics": read_json(a / "dynamics.json"),
            "traces": (read_json(a / "commitment.json") or {}).get("traces", [])}


ANSWER_COLORS = ["#13795b", "#d2551e", "#6a4bc4", "#c28a12", "#1c7fa6", "#b83d73"]
PHASE_COLORS = {"undecided": "#d5dbe2", "tentative": "#e7c98a", "computing": "#8fc1d6", "performative": "#3a4552"}


def river_figure(d: dict, out: Path) -> None:
    """Stacked outcome shares over the reasoning of the trace with the largest fork."""
    import matplotlib.pyplot as plt

    forked = [t for t in d["traces"] if any(f["significant"] for f in t["forks"])]
    if not forked:
        return
    t = max(forked, key=lambda t: max(f["js"] for f in t["forks"] if f["significant"]))
    dist = np.array(t["dist"])
    x = np.array(t["pos"])
    order = [c for c in [t["gold_class"], *range(dist.shape[1])] if c is not None]
    order = list(dict.fromkeys(order))
    order = [c for c in order if dist[:, c].sum() > 0]
    fig, (ax, strip) = plt.subplots(2, 1, figsize=(6.4, 2.9), sharex=True, gridspec_kw={"height_ratios": [6, 0.6], "hspace": 0.08})
    ax.stackplot(x, *[dist[:, c] for c in order], colors=[ANSWER_COLORS[i % 6] for i in range(len(order))], linewidth=0)
    for f in t["forks"]:
        if f["significant"]:
            ax.plot((x[f["from"]] + x[f["from"] + 1]) / 2, 1.04, "v", color=INK, ms=4, clip_on=False)
    last, y = -1e9, 1.08
    for key, label, dash in sorted((k for k in CLOCKS if t["clocks"].get(k[0])), key=lambda k: t["clocks"][k[0]]["pos"]):
        pos = t["clocks"][key]["pos"]
        ax.axvline(pos, color=INK, ls=dash, lw=1)
        y = y + 0.07 if pos - last < 0.08 * t["span_end"] else 1.08  # stack labels of clocks that fire close together
        ax.text(pos, y, label, fontsize=6.5, ha="left", va="bottom", color=INK)
        last = pos
    ax.set(ylim=(0, 1), xlim=(0, t["span_end"]), ylabel="Share of futures")
    ax.grid(False)
    ends = list(x[1:]) + [t["span_end"]]
    for a, b, ph in zip(x, ends, t["phases"]):
        strip.axvspan(a, b, color=PHASE_COLORS[ph], lw=0)
    strip.set(yticks=[], xlabel="Reasoning tokens")
    strip.grid(False)
    save(fig, out, "river")
    plt.close(fig)


def phase_figure(data: list[dict], out: Path) -> None:
    """Share of reasoning tokens in each phase, per run and outcome."""
    import matplotlib.pyplot as plt

    rows = []
    for d in data:
        for group in ("correct", "incorrect"):
            shares = d["summary"].get("phases", {}).get(group)
            if shares and sum(shares.values()) > 0:
                rows.append((f"{d['name']}, {group}", shares))
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(5.6, 0.42 * len(rows) + 0.8))
    for i, (_, shares) in enumerate(rows):
        left = 0.0
        for ph, color in PHASE_COLORS.items():
            ax.barh(i, shares[ph], left=left, color=color, height=0.7, label=ph if i == 0 else None)
            if shares[ph] > 0.07:
                ax.text(left + shares[ph] / 2, i, f"{shares[ph]:.0%}", ha="center", va="center", fontsize=6.5,
                        color="white" if ph == "performative" else INK)
            left += shares[ph]
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set(xlim=(0, 1), xlabel="Share of reasoning tokens")
    ax.invert_yaxis()
    ax.grid(False)
    ax.legend(ncol=4, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    save(fig, out, "phases")
    plt.close(fig)


def panels(n: int, width: float, height: float, **kw):
    """One panel per run, three to a row; unused panels are hidden."""
    import matplotlib.pyplot as plt

    cols = min(n, 3)
    rows = -(-n // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(width * cols, height * rows), squeeze=False,
                             layout="constrained", **kw)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    return fig, list(axes.flat[:n])


def save(fig, out: Path, name: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}")


def write_figures(runs: list[Path], out: Path) -> None:
    import matplotlib.pyplot as plt

    style()
    out.mkdir(parents=True, exist_ok=True)
    data = [load(r) for r in runs]
    names = [d["name"] for d in data]
    for d, run in zip(data, runs):  # several runs of one model: add the last part of the run's name
        if names.count(d["name"]) > 1:
            d["name"] += f", {run.name.rsplit('-', 1)[-1]}"
    x10 = (np.arange(10) + 0.5) / 10

    # 0. The river of the first run's most forking trace, and phase shares per run.
    river_figure(data[0], out)
    phase_figure(data, out)

    # 1. Where traces are heading, by outcome: futures reaching the reference answer.
    fig, axes = panels(len(data), 2.6, 2.3, sharey=True)
    for ax, d in zip(axes, data):
        curves = d["summary"]["curves"]
        for group, dash, label in (("correct", "-", "ends correct"), ("incorrect", "--", "ends wrong")):
            if group in curves:
                ax.plot(x10, np.array(curves[group]["p_gold"], dtype=float), dash, color=INK, label=label)
        ax.set(title=d["name"], xlabel="Share of reasoning done", ylim=(0, 1.02), xlim=(0, 1))
        ax.title.set_fontsize(8)
    for ax in axes[::3]:
        ax.set_ylabel("Futures reaching\nthe reference")
    axes[0].legend(fontsize=7)
    save(fig, out, "commitment_curves")
    plt.close(fig)

    # 2. Cumulative share of traces whose clocks have settled.
    fig, axes = panels(len(data), 2.6, 2.3, sharey=True)
    grid = np.linspace(0, 1, 101)
    for ax, d in zip(axes, data):
        n = max(len(d["traces"]), 1)
        for key, label, dash in CLOCKS:
            fracs = np.array([t["clocks"][key]["frac"] for t in d["traces"] if t["clocks"].get(key)])
            if len(fracs):
                ax.plot(grid, [(fracs <= g).sum() / n for g in grid], dash, color=CLOCK_COLORS[key], label=label)
        ax.set(title=d["name"], xlabel="Share of reasoning done", ylim=(0, 1.02), xlim=(0, 1))
        ax.title.set_fontsize(8)
    for ax in axes[::3]:
        ax.set_ylabel("Traces where the\nclock has fired")
    axes[0].legend(fontsize=6.5)
    save(fig, out, "clock_cdfs")
    plt.close(fig)

    # 3. Probe quality by depth.
    probed = [d for d in data if d["probes"]]
    if probed:
        fig, ax = plt.subplots(figsize=(4.2, 3.4))
        for color, d in zip(RUN_COLORS, data):
            if not d["probes"]:
                continue
            layers = d["probes"]["layers"]
            depth = np.linspace(0, 1, len(layers))
            ax.plot(depth, [layer["p_final"]["auc_within"] for layer in layers], color=color, label=d["name"])
            ax.axhline(d["probes"]["baselines"]["p_final"]["text"]["auc_within"], color=color, ls=":", lw=1.2)
        ax.axhline(0.5, color=INK, lw=0.8)
        ax.set(xlabel="Relative depth", ylabel="AUROC within problems", ylim=(0.4, 0.9))
        ax.legend(fontsize=6.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.2),
                  title="dotted: position and token entropy", title_fontsize=6.5)
        save(fig, out, "probe_depth")
        plt.close(fig)

    # 4. Fork signals.
    dyn = [d for d in data if d["dynamics"] and d["dynamics"]["n_forks"] >= 10]  # fewer forks give no stable AUROC
    if dyn:
        names = list(SIGNALS)
        fig, ax = plt.subplots(figsize=(4.6, 2.8))
        width = 0.8 / len(dyn)
        for i, d in enumerate(dyn):
            color = RUN_COLORS[data.index(d)]  # the run's colour in every other figure
            vals = [d["dynamics"]["signals"][s]["auroc_length_matched"] for s in names]
            ax.barh(np.arange(len(names)) + i * width, vals, height=width, color=color, label=d["name"])
        ax.axvline(0.5, color=INK, lw=0.8)
        ax.set_yticks(np.arange(len(names)) + 0.4 - width / 2, [SIGNALS[s] for s in names])
        ax.set(xlabel="AUROC for forks (length-matched)", xlim=(0.3, 1))
        ax.invert_yaxis()
        if len(dyn) > 1:
            ax.legend(fontsize=7)
        save(fig, out, "fork_signals")
        plt.close(fig)

    # 5. Forced answers versus resampled futures.
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    for color, d in zip(RUN_COLORS, data):
        ax.plot(x10, np.array(d["summary"]["forced_vs_resampled_js"], dtype=float), color=color, label=d["name"])
    ax.set(xlabel="Share of reasoning done", ylabel="JS distance (bits)", xlim=(0, 1), ylim=(0, None))
    ax.legend(fontsize=6.5, loc="lower left")
    save(fig, out, "forced_vs_resampled")
    plt.close(fig)
    write_numbers(runs, out)
    print(f"figures: wrote {out}")


def signed(text: str) -> str:
    """Typeset minus signs as minus signs, not hyphens."""
    return text.replace("-", "\\textminus{}")


def run_numbers(run: Path) -> dict[str, str]:
    """Flat ``key -> formatted value`` for one run, as the paper quotes them."""
    a = run / "analysis"
    s, p, dyn = read_json(a / "summary.json"), read_json(a / "probes.json"), read_json(a / "dynamics.json")
    pc = lambda v: "--" if v is None else f"{100 * v:.0f}\\%"  # noqa: E731
    r2 = lambda v: "--" if v is None else f"{v:.2f}"  # noqa: E731
    med = lambda d: None if not d else d["median"]  # noqa: E731
    n = {
        "traces": str(s["n_traces"]), "items": str(s["n_items"]), "accuracy": pc(s["accuracy"]),
        "valueStart": pc((s["value_at_start"] or {}).get("mean")),
        "decidedBefore": pc(s["decided_before_reasoning"]),
        "postCommit": pc(med(s["post_commit_share"])),
        "settledMedian": pc(med(s["clocks"]["behavior"]["frac"])),
        "writtenMedian": pc(med(s["clocks"]["text"]["frac"])),
        "forcedMedian": pc(med(s["clocks"]["forced"]["frac"])),
        "textLag": pc(med(s["lags"]["text_minus_behavior"])),
        "forcedLag": pc(med(s["lags"]["forced_minus_behavior"])),
        "neverSettled": pc(1 - s["clocks"]["behavior"]["defined"]),
        "forksPerTrace": f"{s['forks']['per_trace']:.2f}",
        "tracesWithFork": pc(s["forks"]["traces_with_fork"]),
        "largestStep": pc(med(s["forks"]["largest_step_share"])),
    }
    for group in ("all", "correct", "incorrect"):
        for ph, v in s.get("phases", {}).get(group, {}).items():
            n[f"{group}{ph.capitalize()}"] = pc(v)
    if s["lags"].get("latent_minus_behavior"):
        n["latentLag"] = pc(med(s["lags"]["latent_minus_behavior"]))
    if p:
        for target, key in (("p_final", "commit"), ("p_gold", "value"), ("settled", "settled")):
            b = p["baselines"].get(target)
            if b is None:  # runs analysed before the settledness target
                continue
            n[f"{key}Layer"] = str(b["layer"])
            if target != "settled":
                n[f"{key}Latent"] = r2(b["latent"]["r2_within"])
                n[f"{key}Text"] = r2(b["text"]["r2_within"])
                n[f"{key}Both"] = r2(b["text+latent"]["r2_within"])
                n[f"{key}Ceiling"] = r2(p["ceiling"][target]["r2_within"])
            for scope, part in (("", b), ("Silent", b.get("silent", {}))):
                for kind, name in (("text", "Text"), ("forced", "Forced"), ("latent", "Latent"), ("window", "Window"),
                                   ("text+latent", "Stack")):
                    if kind in part:
                        n[f"{key}{scope}Auc{name}"] = r2(part[kind]["auc"])
                        n[f"{key}{scope}Within{name}"] = r2(part[kind].get("auc_within"))
                for gain, name in (("latent_minus_text", "Text"), ("latent_minus_forced", "Forced"), ("both_minus_text", "Stack")):
                    g = part.get(gain)
                    for tag, h in (("Gain", g), ("WithinGain", (g or {}).get("within"))):
                        if h:
                            n[f"{key}{scope}{tag}{name}"] = signed(f"{h['gain']:+.2f} [{h['low']:+.2f}, {h['high']:+.2f}]")
            if "silent" in b:
                n[f"{key}SilentN"] = str(b["silent"]["n"])
        n["layers"] = str(len(p["layers"]))
        n["moving"] = str(p["baselines"]["p_final"]["latent"]["n_moving"])
        for e in p["label_efficiency"]:
            tag = f"{int(100 * e['share'])}"
            n[f"soft{tag}"], n[f"hard{tag}"] = r2(e["soft"]["r2"]), r2(e["hard"]["r2"])
            n[f"softWithin{tag}"] = r2(e["soft"].get("auc_within"))
    if dyn:
        for name, v in dyn["signals"].items():
            n["auc" + "".join(w.capitalize() for w in name.split("_"))] = r2(v["auroc_length_matched"])
        n["forks"], n["transitions"] = str(dyn["n_forks"]), str(dyn["n_transitions"])
        n["topChance"] = pc(dyn["top1_chance"])
        for name, v in dyn.get("top1", {}).items():
            n["top" + "".join(w.capitalize() for w in name.split("_"))] = pc(v)
    rob = list(s.get("robustness", {}).values())
    if rob:  # range of each headline number across analysis variants
        for key, get in (("Computing", lambda v: v["phases"]["computing"]), ("Performative", lambda v: v["phases"]["performative"]),
                         ("DecidedBefore", lambda v: v["decided_before_reasoning"])):
            vals = [get(v) for v in rob if get(v) is not None]
            n[f"rob{key}Min"], n[f"rob{key}Max"] = pc(min(vals)), pc(max(vals))
    for group, tag in (("correct", "right"), ("incorrect", "wrong")):  # first and last tenth of the reasoning
        for key, curve in (("Gold", "p_gold"), ("Final", "p_final")):
            c = [v for v in s["curves"].get(group, {}).get(curve, []) if v is not None]
            if c:
                n[f"{tag}{key}First"], n[f"{tag}{key}Last"] = pc(c[0]), pc(c[-1])
    fjs = [v for v in s["forced_vs_resampled_js"] if v is not None]
    if fjs:
        n["forcedJsFirst"], n["forcedJsLast"] = f"{fjs[0]:.2f}", f"{fjs[-1]:.2f}"
    return n


def write_numbers(runs: list[Path], out: Path) -> None:
    lines = ["% Generated by `trajelysis figures`; do not edit.",
             "\\makeatletter",
             "\\def\\setnum#1#2#3{\\expandafter\\def\\csname tj@#1@#2\\endcsname{#3}}",
             "\\def\\tj#1#2{\\@ifundefined{tj@#1@#2}{\\textbf{??}}{\\csname tj@#1@#2\\endcsname}}",
             "\\makeatother"]
    for run in runs:
        for key, value in run_numbers(run).items():
            lines.append(f"\\setnum{{{run.name}}}{{{key}}}{{{value}}}")
    (out / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
