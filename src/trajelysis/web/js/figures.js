// The findings, one page each: a run's (RUN_PAGES) and the comparison across runs (ALL_PAGES). A page
// states its finding as the heading (title), shows one figure or table (draw) and explains it in a numbered
// caption. main.js lists the pages in the contents and frames every one the same way.

import { dotChart, key, lineChart, river } from "./charts.js";
import { CLOCKS, PHASES, classColor, classOrder, escapeHtml, int, loadItem, num, pct, runLabel, signed, tex, traces } from "./util.js";

const bins = (n) => Array.from({ length: n }, (_, i) => (i + 0.5) / n);
const tenths = [0, 0.2, 0.4, 0.6, 0.8, 1];
const shortModel = (ctx) => ctx.run?.label ?? ctx.ix.run.model.split("/").at(-1);
// Within-problem AUROC when the bundle has it, else pooled.
const auc = (s) => s?.auc_within ?? s?.auc;
const lower = (s) => s[0].toLowerCase() + s.slice(1);

function table(head, rows) {
  return `<div class="scroll"><table class="data"><thead>${head}</thead><tbody>${rows.join("")}</tbody></table></div>`;
}

// A gain with its 95% interval; set in bold when the interval excludes zero.
function gain(g) {
  if (!g || !Number.isFinite(g.gain)) return "–";
  const sure = g.low > 0 || g.high < 0;
  return `<span class="${sure ? "sure" : ""}">${signed(g.gain)}</span> <span class="ci">[${num(g.low)}, ${num(g.high)}]</span>`;
}

function outcomes(ix) {
  const all = traces(ix), correct = all.filter((t) => t.correct).length;
  return { n: all.length, correct, wrong: all.length - correct };
}

/* ---------- a run ---------- */

const commitment = {
  id: "commitment", kind: "figure", rail: "Commitment over the trace",
  has: ({ ix }) => !!ix.summary.curves?.all,
  title({ ix }) {
    const c = ix.summary.curves;
    if (c.correct && c.incorrect) {
      return `Correct traces start ${pct(c.correct.p_final[0])} committed to their answer; wrong traces start ${pct(c.incorrect.p_final[0])}`;
    }
    return `Commitment rises from ${pct(c.all.p_final[0])} to ${pct(c.all.p_final.at(-1))} over the reasoning`;
  },
  caption({ ix }) {
    const o = outcomes(ix);
    return `Commitment: the share of the ${ix.run.samples} futures resampled at a cut that reach the trace's own final answer,
      averaged in ten bins of reasoning progress over ${o.correct} correct and ${o.wrong} wrong traces on ${ix.summary.n_items} problems.
      ${ix.summary.curves.all.latent_p_final ? "Dashed: a ridge probe's forecast of the same share from hidden states, out of fold, over all traces." : ""}`;
  },
  draw(box, { ix }) {
    const c = ix.summary.curves, xs = bins(c.all.p_final.length);
    const series = [];
    if (c.correct) series.push({ xs, ys: c.correct.p_final, color: "var(--ans0)", label: "Correct", dots: true });
    if (c.incorrect) series.push({ xs, ys: c.incorrect.p_final, color: "var(--ans1)", label: "Wrong", dots: true });
    if (!series.length) series.push({ xs, ys: c.all.p_final, color: "var(--ink)", label: "All traces", dots: true });
    if (c.all.latent_p_final) series.push({ xs, ys: c.all.latent_p_final, color: "var(--predicted)", dash: "6 4", label: "Hidden-state forecast" });
    lineChart(box, { x: [0, 1], y: [0, 1], xTicks: tenths, xLabel: "Share of reasoning done", yLabel: "Futures reaching the final answer" }, series);
  },
};

const clocks = {
  id: "clocks", kind: "figure", rail: "When each clock fires",
  has: ({ ix }) => !!ix.summary.clocks,
  title({ ix }) {
    const c = ix.summary.clocks, a = c.behavior?.frac?.median, b = c.text?.frac?.median;
    if (!Number.isFinite(a) || !Number.isFinite(b)) return "When each clock fires";
    return `The median trace settles ${a === 0 ? "before it starts reasoning" : `${pct(a)} of the way through its reasoning`}
      but writes its answer ${b >= 0.995 ? "only at the end" : `only ${pct(b)} of the way through`}`;
  },
  caption({ ix }) {
    const theta = pct(ix.summary.commit_threshold);
    return `Share of the ${ix.summary.n_traces} traces in which each clock has fired by each point of the reasoning.
      ${CLOCKS.map(([, name, , help]) => `<b>${name}</b>: ${help.replace("{θ}", theta)}.`).join(" ")}
      A curve that ends below 100% marks traces where that clock never fired.`;
  },
  draw(box, { ix }) {
    const all = traces(ix), xs = Array.from({ length: 101 }, (_, i) => i / 100);
    const series = CLOCKS.filter(([k]) => all.some((t) => t.clocks[k] !== undefined)).map(([k, name, color]) => ({
      xs, color, label: name, dash: k === "latent" ? "6 4" : undefined,
      ys: xs.map((x) => all.filter((t) => t.clocks[k] !== null && t.clocks[k] !== undefined && t.clocks[k] <= x + 1e-9).length / all.length),
    }));
    lineChart(box, { x: [0, 1], y: [0, 1], xTicks: tenths, xLabel: "Share of reasoning done", yLabel: "Traces where the clock has fired" }, series);
  },
};

const phases = {
  id: "phases", kind: "figure", rail: "Where the reasoning goes",
  has: ({ ix }) => !!ix.summary.phases?.all,
  title: ({ ix }) => `${pct(ix.summary.phases.all.computing)} of reasoning tokens come after the futures settle but before a forced answer agrees`,
  caption: () => `Share of reasoning tokens in each phase. Each stretch between two cuts takes the phase of the cut that opens it, set
    by two tests: have the resampled futures settled on the final answer, and does a forced answer already give it?
    ${PHASES.map(([, name, , help]) => `<b>${name}</b>: ${help}.`).join(" ")}
    Solved: how often the model reaches the reference answer when resampled before any reasoning.`,
  draw(box, { ix }) {
    const s = ix.summary, o = outcomes(ix);
    const some = (v) => v && Object.values(v).some((x) => x > 0);
    const groups = [["", [["All traces", s.phases.all, o.n]]]];
    const byOutcome = [];
    if (some(s.phases.correct)) byOutcome.push(["Correct", s.phases.correct, o.correct]);
    if (some(s.phases.incorrect)) byOutcome.push(["Wrong", s.phases.incorrect, o.wrong]);
    if (byOutcome.length > 1) groups.push(["By outcome", byOutcome]);
    const prior = [["solved <50%", "Solved under 50%"], ["solved 50-90%", "Solved 50 to 90%"], ["solved >90%", "Solved over 90%"]]
      .filter(([k]) => s.by_prior?.[k]).map(([k, name]) => [name, s.by_prior[k].phases, s.by_prior[k].n_traces]);
    if (prior.length > 1) groups.push(["By how often the model solves the problem", prior]);
    const byGroup = Object.entries(s.groups?.values || {});
    if (byGroup.length > 1) {
      const name = (g) => (/^\d+$/.test(g) ? `${s.groups.key[0].toUpperCase()}${s.groups.key.slice(1)} ${g}` : g);
      groups.push([`By ${s.groups.key}`, byGroup.map(([g, v]) => [name(g), v.phases, v.n_traces])]);
    }
    const bar = (shares) => PHASES.map(([k, name]) => {
      const w = shares[k] || 0;
      return w > 0 ? `<i class="ph-${k}" style="width:${w * 100}%" title="${name}: ${pct(w)}">${w >= 0.07 ? `<span>${pct(w)}</span>` : ""}</i>` : "";
    }).join("");
    box.innerHTML = `<div class="bars">${groups.map(([head, rows]) => `
        ${head ? `<p class="bars-head">${head}</p>` : ""}
        ${rows.map(([label, shares, n]) => `<div class="bar-row"><span class="bar-label">${escapeHtml(label)} <small>${int(n)}</small></span>
          <div class="share-bar">${bar(shares)}</div></div>`).join("")}`).join("")}
      <div class="bar-row axis"><span></span><div class="bar-scale">${[0, 25, 50, 75, 100].map((t) => `<span style="left:${t}%">${t}%</span>`).join("")}</div></div>
    </div>`;
    box.append(key(PHASES.map(([, name, color]) => ({ label: name, color, shape: "box" }))));
  },
};

const forcing = {
  id: "forcing", kind: "figure", rail: "Forced answers against futures",
  has: ({ ix }) => (ix.summary.forced_vs_resampled_js || []).some(Number.isFinite),
  title({ ix }) {
    const v = ix.summary.forced_vs_resampled_js.filter(Number.isFinite);
    return `Forced answers sit ${num(v[0])} bits from the resampled futures early in the reasoning and ${num(v.at(-1))} bits by the end`;
  },
  caption: ({ ix }) => `Mean Jensen–Shannon distance between two readouts at the same cut: the answers the model gives when cut off and
    forced to answer, and the answers its ${ix.run.samples} resampled futures reach. Zero means the same distribution; one bit means no
    overlap. Many studies read the forced answer as what the model would conclude from that point.`,
  draw(box, { ix }) {
    const v = ix.summary.forced_vs_resampled_js;
    const top = Math.max(0.2, Math.ceil(Math.max(...v.filter(Number.isFinite)) * 10) / 10);
    lineChart(box, { x: [0, 1], y: [0, top], xTicks: tenths, yFmt: (t) => num(t, 1), xLabel: "Share of reasoning done", yLabel: "Distance (bits)" },
      [{ xs: bins(v.length), ys: v, color: "var(--forced)", dots: true }]);
  },
};

const layers = {
  id: "layers", kind: "figure", rail: "Probes by layer",
  has: ({ ix }) => !!ix.probes?.layers?.length,
  title({ ix }) {
    const p = ix.probes, best = p.best_layer.p_final;
    const l = p.layers.find((x) => x.layer === best) ?? p.layers[best];
    return `Hidden states forecast settling best at layer ${best}, with ${num(auc(l.p_final))} AUROC within problems`;
  },
  caption: ({ ix }) => `A ridge probe on each layer's residual stream at the cut token, trained on other problems, forecasts the share of
    futures reaching the final answer (purple) or the reference answer (green). AUROC within problems asks whether the forecast ranks a
    problem's settled cuts above its unsettled ones, so knowing which problems are hard earns nothing. Dotted: the same score for the
    cut's position and token entropy alone. ${ix.probes.layers.length} layers.`,
  draw(box, { ix }) {
    const p = ix.probes, xs = p.layers.map((l) => l.layer);
    const text = auc(p.baselines.p_final.text);
    lineChart(box, {
      x: [xs[0], xs.at(-1)], y: [0.4, 1], yTicks: [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1], yFmt: (t) => num(t, 1), xFmt: (t) => `${t}`,
      xLabel: "Layer", yLabel: "AUROC within problems",
      rules: [{ y: 0.5, label: "Chance", color: "var(--ink-3)" },
        ...(Number.isFinite(text) ? [{ y: text, label: "Position and entropy", color: "var(--predicted)", dash: "1 3" }] : [])],
    }, [
      { xs, ys: p.layers.map((l) => auc(l.p_final)), color: "var(--predicted)", label: "Settled on the final answer" },
      { xs, ys: p.layers.map((l) => auc(l.p_gold)), color: "var(--ans0)", label: "Reaching the reference" },
    ]);
  },
};

const MONITOR_ROWS = [["p_final", "Futures on the final answer"], ["p_gold", "Futures on the reference answer"], ["settled", "Trace has settled"]];

const monitors = {
  id: "monitors", kind: "table", rail: "Monitors compared",
  has: ({ ix }) => !!ix.probes?.baselines?.p_final?.text,
  title({ ix }) {
    const g = ix.probes.baselines.p_final.both_minus_text?.within;
    if (!g) return "What each monitor reads at the cut";
    if (g.low > 0) return `Adding hidden states to position and entropy gains ${signed(g.gain)} AUROC`;
    return "Hidden states add no reliable gain to position and entropy";
  },
  caption: () => `AUROC within problems of monitors that see only what exists at the cut; none knows how the trace ends.
    <b>Position and entropy</b>: how far into the trace the cut falls, and the token entropy before it. <b>Forced</b>: agreement and
    entropy of forced answers. <b>Hidden</b>: a ridge probe on the cut token's hidden state, or on the mean over the 64 tokens before it.
    <b>Stacked</b>: both hidden forecasts stacked on position and entropy, fitted out of fold. The last column subtracts position and
    entropy from stacked, with a 95% bootstrap interval over problems; bold when it excludes zero. Indented rows keep cuts where the
    text has not stated the answer in this step or the next, which rules out a probe that only senses the answer is about to be written.`,
  draw(box, { ix }) {
    const b = ix.probes.baselines;
    const row = (name, v, indent) => `<tr${indent ? ' class="sub"' : ""}><td>${name}</td><td>${num(auc(v.text))}</td><td>${num(auc(v.forced))}</td>
      <td>${num(auc(v.latent))}</td><td>${num(auc(v.window))}</td><td>${num(auc(v["text+latent"]))}</td><td>${gain(v.both_minus_text?.within)}</td></tr>`;
    const rows = MONITOR_ROWS.filter(([k]) => b[k]?.text).flatMap(([k, name]) => [
      row(name, b[k]),
      ...(b[k].silent?.text ? [row(`answer not yet written (${int(b[k].silent.n)} cuts)`, b[k].silent, true)] : []),
    ]);
    box.innerHTML = table(`<tr><th>Target</th><th>Position and entropy</th><th>Forced</th><th>Hidden, cut</th><th>Hidden, 64 tokens</th>
      <th>Stacked</th><th>Stacked minus position and entropy</th></tr>`, rows);
  },
};

const labels = {
  id: "labels", kind: "table", rail: "Probe labels",
  has: ({ ix }) => !!ix.probes?.label_efficiency?.length,
  title({ ix }) {
    const e = ix.probes.label_efficiency.at(-1), a = e.soft.auc, h = e.hard.auc;
    if (Math.max(a, h) < 0.55) return `Neither resampled values nor outcomes train a probe above chance here, ${num(a)} and ${num(h)} AUROC`;
    if (a - h > 0.02) return `Probes trained on resampled values beat probes trained on outcomes, ${num(a)} against ${num(h)} AUROC`;
    if (h - a > 0.02) return `Probes trained on outcomes beat probes trained on resampled values, ${num(h)} against ${num(a)} AUROC`;
    return `Resampled values and outcomes train equally good probes, ${num(a)} and ${num(h)} AUROC`;
  },
  caption: ({ ix }) => `Probes on layer ${ix.probes.best_layer.p_gold} trained on whether each trace ended correct (outcome) or on each
    prefix's resampled chance of reaching the reference answer (resampled value), with a growing share of the training problems. Both
    are scored on held-out problems against the resampled value; AUROC splits it at 50%.`,
  draw(box, { ix }) {
    box.innerHTML = table(`<tr><th rowspan="2">Training problems used</th><th colspan="2" class="group">Resampled value</th><th colspan="2" class="group">Outcome</th></tr>
      <tr><th>R²</th><th>AUROC</th><th>R²</th><th>AUROC</th></tr>`,
    ix.probes.label_efficiency.map((e) => `<tr><td>${pct(e.share)}</td><td>${num(e.soft.r2)}</td><td>${num(e.soft.auc)}</td><td>${num(e.hard.r2)}</td><td>${num(e.hard.auc)}</td></tr>`));
  },
};

const SIGNALS = {
  forecast_jump: "Jump in the hidden-state forecast",
  latent_step: "Distance the hidden state moved",
  latent_turn: "Turn of the hidden state",
  entropy_max: "Peak token entropy",
  entropy_mean: "Mean token entropy",
  surprisal_max: "Most surprising token",
  length: "Step length (control)",
};
const forkSignals = (dyn) => Object.entries(dyn.signals).sort((a, b) => (b[1].auroc_length_matched ?? 0) - (a[1].auroc_length_matched ?? 0));

const forks = {
  id: "forks", kind: "table", rail: "What marks a fork",
  has: ({ ix }) => !!ix.dynamics?.signals && ix.dynamics.n_forks >= 10,
  title({ ix }) {
    const d = ix.dynamics, [k, v] = forkSignals(d).find(([name]) => name !== "length");
    if (!(v.auroc_length_matched >= 0.55)) return `${int(d.n_forks)} forks in ${int(d.n_transitions)} steps, and no signal from one forward pass marks them`;
    return `${int(d.n_forks)} forks in ${int(d.n_transitions)} steps; ${lower(SIGNALS[k] || k)} marks them best, at ${num(v.auroc_length_matched)} AUROC`;
  },
  caption: ({ ix }) => `A fork is a step between two cuts where the futures change beyond sampling noise. Each signal can be read from one
    forward pass over the step. AUROC is computed within quintiles of step length, since longer steps change more on every signal.
    Top-1: how often the step with the largest signal is the trace's largest change (chance ${pct(ix.dynamics.top1_chance)}).`,
  draw(box, { ix }) {
    const d = ix.dynamics;
    box.innerHTML = table(`<tr><th>Signal</th><th>AUROC</th><th class="meter-head"></th><th>Spearman with change</th><th>Top-1</th></tr>`,
      forkSignals(d).map(([k, v]) => `<tr><td>${SIGNALS[k] || k}</td><td>${num(v.auroc_length_matched)}</td>
        <td class="meter-cell"><span class="meter"><i style="left:${Math.min(v.auroc_length_matched ?? 0.5, 0.5) * 100}%;width:${Math.abs((v.auroc_length_matched ?? 0.5) - 0.5) * 100}%"></i></span></td>
        <td>${num(v.spearman_js)}</td><td>${pct(d.top1?.[k])}</td></tr>`));
  },
};

function largestChange(ix) {
  let best = null;
  for (const it of ix.items) for (const t of it.traces) if (!best || (t.max_js || 0) > (best.t.max_js || 0)) best = { it, t };
  return best;
}

const change = {
  id: "change", kind: "figure", rail: "Largest change of mind",
  has: ({ ix }) => (largestChange(ix)?.t.max_js || 0) > 0,
  title: ({ ix }) => `In the run's largest change of mind, the futures move ${num(largestChange(ix).t.max_js)} bits between two cuts`,
  caption({ ix }) {
    const { it, t } = largestChange(ix);
    return `Trace ${t.k + 1} of the problem “${escapeHtml(it.question.length > 240 ? `${it.question.slice(0, 240)}…` : it.question)}”
      Bands: the share of ${ix.run.samples} futures resampled at each cut that reach each answer. Rings: the share of forced answers that give
      the final one. Rules: the four clocks. <a href="#/${ix.id}/problem/${encodeURIComponent(it.id)}/${t.k}">Open this problem</a>.`;
  },
  async draw(box, { ix }) {
    const { it, t } = largestChange(ix);
    const data = await loadItem(ix, it);
    const trace = data.traces.find((x) => x.k === t.k) || data.traces[0];
    const color = classColor(data.classes), order = classOrder(data.classes, data.traces);
    const chart = document.createElement("div");
    box.append(chart);
    river(chart, trace, { color, order });
    box.append(key(order.filter((c) => trace.cuts.some((k) => k.dist[c] > 0))
      .map((c) => ({ label: `${tex(data.classes[c])}${c === data.gold ? " (reference)" : ""}`, color: color(c), shape: "box" }))));
  },
};

const robustness = {
  id: "robustness", kind: "table", rail: "Analysis choices",
  has: ({ ix }) => !!ix.summary.robustness,
  title: ({ ix }) => `The headline numbers under ${Object.keys(ix.summary.robustness).length - 1} other analysis choices`,
  caption: () => `Each row changes one choice and recomputes the headline numbers from the same samples. Computing and performative:
    shares of reasoning tokens. Forced lag: the median share of the reasoning between settling and the forced answer giving the final answer.`,
  draw(box, { ix }) {
    box.innerHTML = table(`<tr><th>Analysis</th><th>Settled before reasoning</th><th>Never settled</th><th>Computing</th><th>Performative</th><th>Forced lag</th></tr>`,
      Object.entries(ix.summary.robustness).map(([name, v]) => `<tr><td>${name[0].toUpperCase()}${escapeHtml(name.slice(1))}</td>
        <td>${pct(v.decided_before_reasoning)}</td><td>${pct(v.never_settled)}</td><td>${pct(v.phases.computing)}</td>
        <td>${pct(v.phases.performative)}</td><td>${pct(v.forced_lag)}</td></tr>`));
  },
};

/* The run's summary: what was measured, and every finding's heading as a list of links. */
export function renderSummary(main, ctx) {
  const { ix, run } = ctx, s = ix.summary, r = ix.run;
  main.innerHTML = `
    <article class="page summary">
      <h1>When does ${escapeHtml(shortModel(ctx))} decide?</h1>
      <div class="abstract">
        <p class="lede">Trajelysis cut each of ${int(s.n_traces)} reasoning traces on ${int(s.n_items)} problems at up to ${r.max_cuts} points,
          and ran the model ${r.samples} more times from every cut. The share of those futures that reach a trace's final answer shows how far
          the model has committed to it. A trace has settled once ${pct(s.commit_threshold)} of its futures reach that answer at every later cut.</p>
        <table class="facts"><tbody>
          <tr><th>Model</th><td>${escapeHtml(r.model)}</td></tr>
          <tr><th>Problems</th><td>${int(s.n_items)}, ${escapeHtml(run?.set ?? r.dataset ?? r.name)}</td></tr>
          <tr><th>Traces</th><td>${int(s.n_traces)}, ${pct(s.accuracy)} correct</td></tr>
          <tr><th>Futures per cut</th><td>${r.samples}, at temperature ${r.temperature}</td></tr>
          <tr><th>Settled before reasoning</th><td>${pct(s.decided_before_reasoning)} of traces</td></tr>
        </tbody></table>
      </div>
      <h2>Findings</h2>
      <ol class="findings">${ctx.pages.filter((p) => p.kind).map((p) => `
        <li><a href="#/${ix.id}/${p.id}"><span class="n">${ctx.numbers.get(p)}</span><span class="t">${escapeHtml(p.title(ctx))}</span></a></li>`).join("")}
      </ol>
      <p class="more"><a href="#/${ix.id}/problems">Read the traces of all ${int(s.n_items)} problems</a></p>
    </article>`;
}

export const RUN_PAGES = [
  { id: "summary", group: "Run", rail: "Summary", render: renderSummary },
  commitment, clocks, phases, forcing, layers, monitors, labels, forks, change, robustness,
];

/* ---------- across runs ---------- */

const runColor = (i) => `var(--run${i % 6})`;
const median = (ix, k) => ix.summary.clocks?.[k]?.frac?.median;

const runsTable = {
  id: "runs", kind: "table", rail: "All runs side by side",
  title: ({ runs }) => `${runs.length} runs side by side`,
  caption: () => `Settled, forced and written: the median share of the reasoning before each clock fires. Forks: significant changes in
    the futures per trace. AUROC: within problems, for the stacked monitor and for position and entropy alone, settled on the final answer.`,
  draw(box, { runs, indexes }) {
    box.innerHTML = table(`<tr><th>Run</th><th>Traces</th><th>Correct</th><th>Settled before reasoning</th><th>Settled</th><th>Forced</th>
      <th>Written</th><th>Forks per trace</th><th>AUROC, stacked</th><th>AUROC, position and entropy</th></tr>`,
    indexes.map((ix, i) => {
      const s = ix.summary, b = ix.probes?.baselines?.p_final;
      return `<tr><td class="run"><i class="sw box" style="--c:${runColor(i)}"></i><a href="#/${ix.id}/summary">${escapeHtml(runLabel(runs[i]))}</a></td>
        <td>${int(s.n_traces)}</td><td>${pct(s.accuracy)}</td><td>${pct(s.decided_before_reasoning)}</td><td>${pct(median(ix, "behavior"))}</td>
        <td>${pct(median(ix, "forced"))}</td><td>${pct(median(ix, "text"))}</td><td>${num(s.forks?.per_trace)}</td>
        <td>${num(auc(b?.["text+latent"]))}</td><td>${num(auc(b?.text))}</td></tr>`;
    }));
  },
};

const runsCommitment = {
  id: "commitment", kind: "figure", rail: "Commitment by run",
  title: () => "Commitment through the reasoning, by run",
  caption: () => `Mean share of resampled futures that reach each trace's final answer, in ten bins of reasoning progress, over every trace of each run.`,
  draw(box, { runs, indexes }) {
    lineChart(box, { x: [0, 1], y: [0, 1], xTicks: tenths, xLabel: "Share of reasoning done", yLabel: "Futures reaching the final answer" },
      indexes.map((ix, i) => ({ xs: bins(ix.summary.curves.all.p_final.length), ys: ix.summary.curves.all.p_final, color: runColor(i), label: runLabel(runs[i]) })));
  },
};

const runsClocks = {
  id: "clocks", kind: "figure", rail: "Clocks by run",
  title({ indexes }) {
    const before = indexes.filter((ix) => median(ix, "behavior") < median(ix, "text")).length;
    return before === indexes.length ? `In all ${indexes.length} runs the median trace settles before it writes its answer`
      : `The median trace settles before it writes its answer in ${before} of ${indexes.length} runs`;
  },
  caption: () => `Median share of the reasoning before each clock fires, over the traces where it fires. <b>Settled</b>: the resampled
    futures reach the final answer from then on. <b>Forced</b>: a forced answer gives it from then on. <b>Written</b>: the text first states it.`,
  draw(box, { runs, indexes }) {
    const marks = [["behavior", "Settled", "var(--settled)"], ["forced", "Forced", "var(--forced)"], ["text", "Written", "var(--written)"]];
    dotChart(box, { x: [0, 1], xTicks: tenths, xLabel: "Share of reasoning done" }, indexes.map((ix, i) => {
      const points = marks.map(([k, , color]) => ({ x: median(ix, k), color })).filter((p) => Number.isFinite(p.x));
      return { label: runLabel(runs[i]), span: [Math.min(...points.map((p) => p.x)), Math.max(...points.map((p) => p.x))], points };
    }));
    box.append(key(marks.map(([, label, color]) => ({ label, color, shape: "dot" }))));
  },
};

const runsGain = {
  id: "gain", kind: "figure", rail: "Gain from hidden states",
  has: ({ indexes }) => indexes.some((ix) => ix.probes?.baselines?.p_final?.both_minus_text),
  title({ indexes }) {
    const g = indexes.map((ix) => ix.probes?.baselines?.p_final?.both_minus_text?.within).filter(Boolean);
    const sure = g.filter((x) => x.low > 0).length;
    return `Hidden states add a reliable gain to position and entropy in ${sure ? `${sure} of ${g.length}` : `none of the ${g.length}`} runs`;
  },
  caption: () => `Within-problem AUROC of the stacked monitor (position, entropy and both hidden-state forecasts) minus that of position and
    entropy alone, for whether the futures have settled on the final answer. Bars: 95% bootstrap intervals over problems.`,
  draw(box, { runs, indexes }) {
    const rows = indexes.map((ix, i) => [ix.probes?.baselines?.p_final?.both_minus_text?.within, i]).filter(([g]) => g);
    const reach = Math.max(0.05, ...rows.flatMap(([g]) => [Math.abs(g.low), Math.abs(g.high)]));
    const lim = Math.ceil(reach * 50) / 50;
    dotChart(box, { x: [-lim, lim], xTicks: [-lim, -lim / 2, 0, lim / 2, lim], xFmt: (t) => signed(t), xLabel: "Gain in AUROC within problems", rules: [{ x: 0 }] },
      rows.map(([g, i]) => ({ label: runLabel(runs[i]), span: [g.low, g.high], points: [{ x: g.gain, color: runColor(i), label: signed(g.gain) }] })));
  },
};

const runsDepth = {
  id: "depth", kind: "figure", rail: "Probes by depth",
  has: ({ indexes }) => indexes.some((ix) => ix.probes?.layers?.length),
  title: () => "Probe AUROC by relative depth, by run",
  caption: () => `Within-problem AUROC of a ridge probe on each layer's hidden state at the cut, forecasting whether the futures have settled
    on the final answer, against the layer's depth as a share of the model's layers.`,
  draw(box, { runs, indexes }) {
    lineChart(box, { x: [0, 1], y: [0.4, 1], xTicks: tenths, yTicks: [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1], yFmt: (t) => num(t, 1),
      xLabel: "Relative depth", yLabel: "AUROC within problems", rules: [{ y: 0.5, label: "Chance", color: "var(--ink-3)" }] },
    indexes.map((ix, i) => [ix, i]).filter(([ix]) => ix.probes?.layers?.length).map(([ix, i]) => ({
      xs: ix.probes.layers.map((_, l) => l / (ix.probes.layers.length - 1)), ys: ix.probes.layers.map((l) => auc(l.p_final)),
      color: runColor(i), label: runLabel(runs[i]),
    })));
  },
};

export const ALL_PAGES = [runsTable, runsCommitment, runsClocks, runsGain, runsDepth];
