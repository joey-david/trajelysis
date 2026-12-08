// Compare runs: the same measurements, one colour per model.

import { lines } from "./charts.js";
import { loadIndex, escapeHtml, fmtPct } from "./main.js";

const COLORS = ["var(--a0)", "var(--a1)", "var(--a2)", "var(--a4)", "var(--a3)", "var(--a5)"];
const short = (m) => m.split("/").at(-1);

function cdf(values, grid, n) {
  return grid.map((g) => values.filter((v) => v !== null && v <= g).length / Math.max(n, 1));
}

export async function renderCompare(app, runs) {
  const indexes = await Promise.all(runs.map((r) => loadIndex(r.id)));
  // Several runs of one model: add the last part of each run's id, as the paper figures do.
  const models = indexes.map((ix) => short(ix.run.model));
  const labels = models.map((m, i) => (models.filter((x) => x === m).length > 1 ? `${m}, ${runs[i].id.split("-").pop()}` : m));
  const legend = `<div class="legend">${labels.map((label, i) => `<span><i class="swatch line" style="background:${COLORS[i % COLORS.length]}"></i>${escapeHtml(label)}</span>`).join("")}</div>`;
  const f2 = (v) => (Number.isFinite(v) ? v.toFixed(2) : "–");
  const rows = indexes.map((ix, i) => {
    const s = ix.summary, b = ix.probes?.baselines?.p_final;
    return `<tr><td>${escapeHtml(short(ix.run.model))}<br><span class="note">${escapeHtml(runs[i].id)}</span></td><td>${s.n_traces}</td><td>${fmtPct(s.accuracy)}</td>
      <td>${fmtPct(s.decided_before_reasoning)}</td><td>${fmtPct(s.clocks.forced.frac?.median)}</td><td>${fmtPct(s.clocks.text.frac?.median)}</td>
      <td>${fmtPct(s.phases.all.computing)}</td><td>${fmtPct(s.phases.all.performative)}</td>
      <td>${s.forks.per_trace}</td><td>${b ? `${f2(b.latent.auc_within ?? b.latent.auc)} / ${f2(b.text.auc_within ?? b.text.auc)}` : "–"}</td></tr>`;
  }).join("");
  app.innerHTML = `
    <div class="question-head"><div><h1>Compare runs</h1>
      <p class="lede">The same measurements for each model, on the problems each run sampled.</p></div></div>
    <div class="scroll"><table class="data">
      <thead><tr><th>Run</th><th>Traces</th><th>Correct</th><th>Settled before reasoning</th><th>Forced gives it (median)</th>
        <th>Written (median)</th><th>Computing</th><th>Performative</th><th>Forks per trace</th><th>Probe / text AUROC</th></tr></thead>
      <tbody>${rows}</tbody>
    </table></div>
    <p class="note">Forced and written: median share of the reasoning before each clock fires. Computing and performative: shares of reasoning
      tokens. AUROC: telling settled cuts from unsettled ones of the same problem, out of fold; text is position and token entropy.</p>
    <section class="section"><header><h2>Commitment over the trace</h2><p>Share of futures reaching each trace's final answer.</p></header><div class="chart" id="cmp-curve"></div></section>
    <section class="section"><header><h2>When the clocks fire</h2><p>Share of traces where the futures have settled (solid), a forced answer gives the
      final answer (dotted), and the text has declared it (dashed).</p></header><div class="chart" id="cmp-cdf"></div></section>
    <section class="section"><header><h2>Probes by depth</h2><p>AUROC within problems of a ridge probe telling settled cuts from unsettled ones, against relative depth.</p></header><div class="chart" id="cmp-depth"></div></section>`;

  const x10 = Array.from({ length: 10 }, (_, i) => (i + 0.5) / 10);
  lines(app.querySelector("#cmp-curve"), indexes.map((ix, i) => ({ xs: x10, ys: ix.summary.curves.all.p_final, color: COLORS[i % COLORS.length] })),
    { xLabel: "Share of reasoning done", yLabel: "Futures reaching final" });
  app.querySelector("#cmp-curve").insertAdjacentHTML("beforeend", legend);

  const grid = Array.from({ length: 101 }, (_, i) => i / 100);
  const cdfSeries = indexes.flatMap((ix, i) => {
    const traces = ix.items.flatMap((it) => it.traces);
    const color = COLORS[i % COLORS.length];
    return [
      { xs: grid, ys: cdf(traces.map((t) => t.clocks.behavior), grid, traces.length), color },
      { xs: grid, ys: cdf(traces.map((t) => t.clocks.forced), grid, traces.length), color, dash: "1 3" },
      { xs: grid, ys: cdf(traces.map((t) => t.clocks.text), grid, traces.length), color, dash: "5 4" },
    ];
  });
  lines(app.querySelector("#cmp-cdf"), cdfSeries, { xLabel: "Share of reasoning done", yLabel: "Traces" });
  app.querySelector("#cmp-cdf").insertAdjacentHTML("beforeend", legend);

  const probed = indexes.map((ix, i) => [ix, i]).filter(([ix]) => ix.probes);
  if (probed.length) {
    lines(app.querySelector("#cmp-depth"), probed.map(([ix, i]) => ({
      xs: ix.probes.layers.map((_, l) => l / (ix.probes.layers.length - 1)),
      ys: ix.probes.layers.map((l) => l.p_final.auc_within ?? l.p_final.auc), color: COLORS[i % COLORS.length],
    })), { y: [0.4, 1], yFmt: (v) => v.toFixed(1), xLabel: "Relative depth", yLabel: "AUROC" });
    app.querySelector("#cmp-depth").insertAdjacentHTML("beforeend", legend);
  } else {
    app.querySelector("#cmp-depth").closest("section").hidden = true;
  }
}
