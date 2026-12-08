// Findings view: the run's results, written as statements with their evidence.

import { PHASES, curves, layerProfile, lines, phaseBars, river } from "./charts.js";
import { classColor, classOrder, escapeHtml, fmtPct, loadItem, modelLabel, tex, typeset } from "./main.js";
import { CLOCKS } from "./trace.js";

const SIGNAL_NAMES = {
  forecast_jump: "Jump in the hidden-state forecast",
  latent_step: "Distance the hidden state moved",
  latent_turn: "Turn of the hidden state (cosine)",
  entropy_max: "Peak token entropy in the segment",
  entropy_mean: "Mean token entropy in the segment",
  surprisal_max: "Most surprising token in the segment",
  length: "Segment length (control)",
};


function section(title, body, note) {
  const s = document.createElement("section");
  s.className = "section";
  s.innerHTML = `<header><h2>${title}</h2><p>${body}</p>${note ? `<p class="note">${note}</p>` : ""}</header><div class="chart"></div>`;
  return s;
}

function stat(value, label) {
  return `<div class="figure-stat"><b>${value}</b><span>${label}</span></div>`;
}

export async function renderAtlas(app, index) {
  const s = index.summary;
  const run = index.run;
  const probes = index.probes;
  const dyn = index.dynamics;
  const med = (d) => (d ? d.median : null);
  app.replaceChildren();

  // ---- hero: the one-sentence answer, and the shape of deciding
  const hero = document.createElement("div");
  hero.className = "hero";
  hero.innerHTML = `
    <div>
      <h1>When does ${escapeHtml(modelLabel())} decide?</h1>
      <p class="lede">At ${run.max_cuts} points in each of ${s.n_traces} reasoning traces (${s.n_items} problems),
        the model was resampled ${run.samples} times from that exact prefix. A trace has <em>settled</em> once
        ${fmtPct(s.commit_threshold)} of those futures reach its final answer and stay there.</p>
      <div class="figures">
        ${stat(fmtPct(s.decided_before_reasoning), "of traces are settled before the first reasoning token")}
        ${stat(fmtPct(med(s.post_commit_share)), "of the median trace's reasoning comes after its outcome is settled")}
        ${stat(fmtPct(med(s.lags.text_minus_behavior)), "of the reasoning, at the median, lies between settling and writing the answer")}
        ${stat(fmtPct(s.phases.all.computing), "of reasoning tokens are settled, yet a forced answer still misses")}
      </div>
    </div>
    <div>
      <div class="chart" id="shape"></div>
      <div class="legend">
        <span><i class="swatch line" style="background:var(--a0)"></i>Correct traces</span>
        ${s.curves.incorrect ? `<span><i class="swatch line" style="background:var(--a1)"></i>Wrong traces</span>` : ""}
        ${s.curves.all?.latent_p_final ? `<span style="color:var(--clock-predicted)"><i class="swatch dash"></i>Hidden-state forecast (all)</span>` : ""}
      </div>
      <p class="note" style="margin-top:.5rem">Share of resampled futures that reach each trace's own final answer, averaged in ten bins of reasoning progress.</p>
    </div>`;
  app.append(hero);
  const shape = [];
  if (s.curves.correct) shape.push({ values: s.curves.correct.p_final, color: "var(--a0)" });
  if (s.curves.incorrect) shape.push({ values: s.curves.incorrect.p_final, color: "var(--a1)" });
  if (s.curves.all?.latent_p_final) shape.push({ values: s.curves.all.latent_p_final, color: "var(--clock-predicted)", dash: "5 3" });
  curves(hero.querySelector("#shape"), shape, { yLabel: "Futures reaching the final answer" });

  // ---- where the reasoning tokens go
  if (s.phases) {
    const sec = section(`${fmtPct(s.phases.all.computing)} of the reasoning is settled before a forced answer gives it`,
      `Each stretch of reasoning is classed by two tests at the cut where it starts: have the resampled futures settled on the
       final answer, and does a forced answer already give it?`,
      PHASES.map(([, label, , help]) => `<b>${label}</b>: ${help}.`).join(" ") +
      " “Solved” groups problems by how often the model reaches the reference answer when resampled before any reasoning.");
    app.append(sec);
    const groups = [["All traces", s.phases.all]];
    if (s.phases.correct && Object.values(s.phases.correct).some((v) => v > 0)) groups.push(["Correct", s.phases.correct]);
    if (s.phases.incorrect && Object.values(s.phases.incorrect).some((v) => v > 0)) groups.push(["Wrong", s.phases.incorrect]);
    const byGroup = s.groups?.values || {};
    if (Object.keys(byGroup).length > 1) {
      const name = (g) => (/^\d+$/.test(g) ? `${s.groups.key[0].toUpperCase()}${s.groups.key.slice(1)} ${g}` : g);
      for (const [g, v] of Object.entries(byGroup)) groups.push([`${name(g)} (${v.n_traces})`, v.phases]);
    }
    for (const g of ["solved <50%", "solved 50-90%", "solved >90%"]) {
      const v = s.by_prior?.[g];
      if (v) groups.push([`${g[0].toUpperCase()}${g.slice(1)} (${v.n_traces})`, v.phases]);
    }
    phaseBars(sec.querySelector(".chart"), groups);
    sec.querySelector(".chart").insertAdjacentHTML("beforeend",
      `<div class="legend">${PHASES.map(([, label, color]) => `<span><i class="swatch" style="background:${color}"></i>${label}</span>`).join("")}</div>`);
  }

  // ---- one trace that forks, drawn in full
  const candidates = index.items.flatMap((it) => it.traces.map((t) => ({ it, t })));
  const featured = candidates.sort((a, b) => (b.t.max_js || 0) - (a.t.max_js || 0))[0];
  if (featured && featured.t.max_js > 0) {
    const data = await loadItem(featured.it);
    const trace = data.traces.find((t) => t.k === featured.t.k) || data.traces[0];
    const color = classColor(data.classes);
    const order = classOrder(data.classes, data.traces);
    const sec = section("The run's largest change of mind",
      `Each band is the share of ${run.samples} continuations, resampled from that point, that reach an answer.`,
      `${escapeHtml(featured.it.question.slice(0, 220))}${featured.it.question.length > 220 ? "…" : ""}`);
    app.append(sec);
    typeset(sec.querySelector(".note"), true);
    const chart = sec.querySelector(".chart");
    river(chart, trace, { classColor: color, classOrder: order, clockLabels: CLOCKS.map(([k, l]) => [k, l]), height: 260,
      onCut: () => (location.hash = `#/trace/${encodeURIComponent(featured.it.id)}/${trace.k}`) });
    chart.insertAdjacentHTML("beforeend", `<div class="legend">${order.filter((c) => trace.cuts.some((cut) => cut.dist[c] > 0))
      .map((c) => `<span><i class="swatch" style="background:${color(c)}"></i>${tex(data.classes[c])}${c === data.gold ? " (reference)" : ""}</span>`).join("")}
      <a href="#/trace/${encodeURIComponent(featured.it.id)}/${trace.k}">Read this trace</a></div>`);
  }

  // ---- clocks: when each one fires, as a share of traces
  const traces = index.items.flatMap((it) => it.traces);
  const xs = Array.from({ length: 101 }, (_, i) => i / 100);
  const fired = (key) => xs.map((x) => traces.filter((t) => t.clocks[key] !== null && t.clocks[key] !== undefined && t.clocks[key] <= x + 1e-9).length / traces.length);
  const clockSeries = [["behavior", "Settled", "var(--ink)"], ["text", "Written", "var(--clock-written)"],
    ["forced", "Forced", "var(--clock-forced)"], ["latent", "Predicted", "var(--clock-predicted)"]]
    .filter(([key]) => traces.some((t) => t.clocks[key] !== undefined));
  const settledAt = s.clocks.behavior?.frac?.median, writtenAt = s.clocks.text?.frac?.median;
  const clocks = section(Number.isFinite(settledAt) && Number.isFinite(writtenAt)
    ? `Futures settle at ${fmtPct(settledAt)} of the reasoning; the text says so at ${fmtPct(writtenAt)}` : "Four clocks per trace",
    `For each clock, the share of traces where it has fired by a given point in the reasoning. The gap between the
     black and amber lines is reasoning done after the outcome was settled and before the text says so.`,
    `Settled: resampled futures reach the final answer from here on. Written: the text declares the answer. Forced: the
     model, cut off and asked to answer, gives its final answer from here on. Predicted: a hidden-state probe forecasts settling.
     A line that ends below 100% marks traces where that clock never fired.`);
  app.append(clocks);
  const holder = clocks.querySelector(".chart");
  lines(holder, clockSeries.map(([key, , color]) => ({ xs, ys: fired(key), color, dash: key === "latent" ? "5 3" : undefined })),
    { xLabel: "Share of reasoning done", yLabel: "Traces where the clock has fired", height: 300 });
  holder.insertAdjacentHTML("beforeend", `<div class="legend">${clockSeries.map(([, label, color]) =>
    `<span><i class="swatch line" style="background:${color}"></i>${label}</span>`).join("")}</div>`);

  // ---- probes
  if (probes) {
    const L = probes.layers.length;
    const pf = probes.baselines.p_final;
    const f3 = (v) => (Number.isFinite(v) ? v.toFixed(2) : "–");
    // Head the section with what the stacked test found: what hidden states add to position and entropy.
    const add = pf.both_minus_text?.within;
    const title = !add ? "Reading commitment from hidden states"
      : add.low > 0 ? `Hidden states add ${add.gain.toFixed(2)} AUROC to position and entropy`
      : "Hidden states add nothing reliable to position and entropy";
    const sec = section(title,
      `A ridge probe on each layer's residual stream forecasts what resampling measures, on problems it never saw in training.
       AUROC within problems asks whether it tells settled cuts from unsettled ones of the same problem, so knowing
       which problems are hard earns nothing. Every input is one a monitor has at the cut: none knows how the trace ends.`,
      `Dotted: position and token entropy alone.`);
    app.append(sec);
    const chart = sec.querySelector(".chart");
    layerProfile(chart, [
      { values: probes.layers.map((l) => l.p_final.auc_within ?? l.p_final.auc), color: "var(--clock-predicted)" },
      { values: probes.layers.map((l) => l.p_gold.auc_within ?? l.p_gold.auc), color: "var(--a0)" },
    ], {
      layers: L, yMin: 0.4, yLabel: "AUROC",
      hlines: [
        { value: 0.5, color: "var(--ink-3)", dash: "2 4", label: "chance" },
        { value: pf.text.auc_within ?? pf.text.auc, color: "var(--clock-predicted)", dash: "1 3", label: "position, token entropy" },
      ],
    });
    const ci = (g) => (g && Number.isFinite(g.gain) ? `${g.gain >= 0 ? "+" : ""}${g.gain.toFixed(2)} <span class="note">[${g.low.toFixed(2)}, ${g.high.toFixed(2)}]</span>` : "–");
    // Within-problem AUROC first, pooled AUROC after it in grey.
    const auc = (s) => (s ? `${f3(s.auc_within)} <span class="note">${f3(s.auc)}</span>` : "–");
    const row = (name, b) => `<tr><td>${name}</td><td>${auc(b.text)}</td><td>${auc(b.forced)}</td>
      <td>${auc(b.latent)}</td><td>${auc(b.window)}</td><td>${auc(b["text+latent"])}</td>
      <td>${ci(b.latent_minus_text?.within)}</td><td>${ci(b.latent_minus_forced?.within)}</td><td>${ci(b.both_minus_text?.within)}</td></tr>`;
    const st = probes.baselines.settled;
    const silent = (b) => (b.silent ? row(`&ensp;answer not written yet, nor in the next step (${b.silent.n} cuts)`, b.silent) : "");
    chart.insertAdjacentHTML("beforeend", `
      <div class="legend">
        <span><i class="swatch line" style="background:var(--clock-predicted)"></i>Settled on the final answer</span>
        <span><i class="swatch line" style="background:var(--a0)"></i>Likely to reach the reference answer</span>
      </div>
      <div class="scroll"><table class="data" style="margin-top:1.5rem">
        <thead><tr><th>AUROC within problems <span class="note">(grey: pooled)</span></th><th>Position, token entropy</th><th>Forced-answer agreement</th>
          <th>Hidden, cut token</th><th>Hidden, last 64 tokens</th><th>Text and hidden</th>
          <th>Hidden over text</th><th>Hidden over forced</th><th>Adding hidden to text</th></tr></thead>
        <tbody>${row("Settled on its final answer", pf)}${silent(pf)}${st ? row("Settled on any answer", st) + silent(st) : ""}</tbody>
      </table></div>
      <p class="note" style="margin-top:.5rem">Out of fold, grouped by problem; gains are within problems, with 95% intervals from
        resampling problems. Pooled AUROC also rewards knowing which problems stay open. Position and token entropy are free;
        forced answers cost extra generation at every cut, and only their agreement counts, since a monitor knows neither
        the final nor the reference answer.
        Hidden: a ridge probe on layer ${pf.layer} at the cut token, or on the mean of the middle layer over the 64 tokens before the cut.
        Text and hidden: both hidden forecasts stacked on position and entropy, the direct test of whether hidden states add anything.
        The second row rules out a probe that only senses the answer is about to be written
        (<a href="https://arxiv.org/abs/2611.11892">Han et al., 2026</a>).</p>`);

    const eff = probes.label_efficiency;
    const eSec = section("Resampled labels versus realised outcomes",
      `The usual probe learns from whether each trace ended up correct. Labelling each prefix with its resampled value
       is a less noisy target. Both probes are scored against the resampled value on held-out problems.`);
    app.append(eSec);
    eSec.querySelector(".chart").innerHTML = `
      <table class="data">
        <thead><tr><th></th><th colspan="2">Trained on resampled value</th><th colspan="2">Trained on realised outcome</th></tr>
          <tr><th>Training problems used</th><th>R²</th><th>AUROC</th><th>R²</th><th>AUROC</th></tr></thead>
        <tbody>${eff.map((e) => `<tr><td>${fmtPct(e.share)}</td><td>${f3(e.soft.r2)}</td><td>${f3(e.soft.auc)}</td><td>${f3(e.hard.r2)}</td><td>${f3(e.hard.auc)}</td></tr>`).join("")}</tbody>
      </table>
      <p class="note" style="margin-top:.5rem">Scored against the resampled chance of reaching the reference answer (AUROC: above or below 50%), layer ${probes.best_layer.p_gold}.</p>`;
  }

  // ---- forks
  if (dyn && dyn.signals && dyn.n_forks < 10) {
    const sec = section("What marks a fork",
      `A fork is a step between two cuts where the futures change beyond sampling noise. This run has ${dyn.n_forks} fork${dyn.n_forks === 1 ? "" : "s"}
       in ${dyn.n_transitions} steps, too few to score which signals point at them.`);
    sec.querySelector(".chart").remove();
    app.append(sec);
  } else if (dyn && dyn.signals) {
    const sec = section("What marks a fork",
      `A fork is a step between two cuts where the futures change beyond sampling noise (${dyn.n_forks} of ${dyn.n_transitions} steps).
       Which signals, readable from one forward pass, point at them?`,
      `AUROC within segment-length quintiles, since longer steps change more on every signal. Top-1: how often the step with the largest signal is the trace's largest change (chance ${fmtPct(dyn.top1_chance)}).`);
    app.append(sec);
    const entries = Object.entries(dyn.signals).sort((a, b) => (b[1].auroc_length_matched || 0) - (a[1].auroc_length_matched || 0));
    sec.querySelector(".chart").innerHTML = `
      <table class="data">
        <thead><tr><th>Signal</th><th>AUROC</th><th class="bar"></th><th>Spearman with change</th><th>Top-1</th></tr></thead>
        <tbody>${entries.map(([k, v]) => `
          <tr><td>${SIGNAL_NAMES[k] || k}</td><td>${Number.isFinite(v.auroc_length_matched) ? v.auroc_length_matched.toFixed(3) : "–"}</td>
            <td class="bar"><div class="meter chance" style="--chance:50%"><i style="width:${Math.max(0, (v.auroc_length_matched || 0.5)) * 100}%"></i></div></td>
            <td>${Number.isFinite(v.spearman_js) ? v.spearman_js.toFixed(3) : "–"}</td><td>${fmtPct(dyn.top1?.[k])}</td></tr>`).join("")}
        </tbody>
      </table>`;
  }

  // ---- forced answering as a proxy
  if (s.forced_vs_resampled_js?.some((v) => v !== null)) {
    const sec = section("Forced answers versus resampled futures",
      `Many studies cut the reasoning and force an answer. How far is that readout from what the model would actually go on to answer?`,
      `Jensen-Shannon distance (bits) between the forced-answer distribution and the resampled-futures distribution at the same cut.`);
    app.append(sec);
    const max = Math.max(0.2, ...s.forced_vs_resampled_js.filter((v) => v !== null));
    curves(sec.querySelector(".chart"), [{ values: s.forced_vs_resampled_js, color: "var(--clock-forced)" }], {
      yMax: Math.ceil(max * 10) / 10, yTicks: [0, max / 2, max].map((v) => Math.round(v * 100) / 100),
      yFmt: (v) => v.toFixed(2), yLabel: "Distance (bits)", height: 240,
    });
  }

  // ---- robustness: the headline numbers under other analysis choices
  if (s.robustness) {
    const sec = section("How much the choices matter",
      `Each row changes one choice in the analysis and recomputes the headline numbers from the same samples.`);
    app.append(sec);
    sec.querySelector(".chart").innerHTML = `
      <table class="data">
        <thead><tr><th>Analysis</th><th>Settled before reasoning</th><th>Never settled</th><th>Computing</th><th>Performative</th><th>Forced lags settled by</th></tr></thead>
        <tbody>${Object.entries(s.robustness).map(([name, v]) => `<tr><td>${name[0].toUpperCase()}${name.slice(1)}</td>
          <td>${fmtPct(v.decided_before_reasoning)}</td><td>${fmtPct(v.never_settled)}</td><td>${fmtPct(v.phases.computing)}</td>
          <td>${fmtPct(v.phases.performative)}</td><td>${fmtPct(v.forced_lag)}</td></tr>`).join("")}</tbody>
      </table>
      <p class="note" style="margin-top:.5rem">Computing and performative: shares of reasoning tokens. Forced lag: median share of the
        reasoning between settling and the forced answer giving the final answer.</p>`;
  }

  const end = document.createElement("section");
  end.className = "section";
  end.innerHTML = `<header><h2>Read the traces</h2><p>Every number above comes from traces you can open, cut by cut.</p></header>
    <div><a class="answer-chip" href="#/trace">Open the trace reader</a></div>`;
  app.append(end);
}
