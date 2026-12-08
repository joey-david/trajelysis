// Latent paths view: each trace's hidden states over time, in a 3-D PCA shared by the item's traces.

import { escapeHtml, fmtPct, loadItem, tex, typeset } from "./main.js";

const SYMBOLS = [["diamond", "◆"], ["circle", "●"], ["square", "■"], ["cross", "✚"], ["x", "✖"]];

export async function renderLatent(app, index, [itemId]) {
  const entry = index.items.find((e) => e.id === itemId) || index.items[0];
  app.innerHTML = `
    <div class="question-head">
      <div>
        <h2>Latent paths</h2>
        <p class="lede">Hidden states of every trace of one problem, projected on three shared principal axes.
          Colour shows the share of resampled futures that reach that trace's final answer, so you can watch
          paths settle into their answers.</p>
      </div>
      <label class="note">Problem<br><select id="latent-item" style="max-width:420px;padding:.45rem;border-radius:8px;border:1px solid var(--rule-2);background:var(--panel)"></select></label>
    </div>
    <div class="latent-stage" id="latent-plot"></div>
    <div class="legend" id="latent-legend"></div>
    <p class="note" id="latent-note" style="margin-top:.75rem"></p>`;
  const select = app.querySelector("#latent-item");
  for (const e of index.items) {
    const o = document.createElement("option");
    o.value = e.id;
    o.textContent = e.question.slice(0, 90);
    if (e === entry) o.selected = true;
    select.append(o);
  }
  select.addEventListener("change", () => (location.hash = `#/latent/${encodeURIComponent(select.value)}`));

  const data = await loadItem(entry);
  const traces = data.traces.filter((t) => t.trajectory);
  const holder = app.querySelector("#latent-plot");
  if (!traces.length || !window.Plotly) {
    holder.innerHTML = `<p class="empty">No token-level hidden states were captured for this problem.</p>`;
    return;
  }
  // Resolve a theme variable (a light-dark() pair) to the colour in use, which Plotly needs.
  const probe = holder.appendChild(document.createElement("i"));
  const v = (name) => { probe.style.color = `var(${name})`; return getComputedStyle(probe).color; };
  const colorscale = [[0, v("--a1")], [0.5, v("--a3")], [1, v("--a0")]];
  const plots = [];
  traces.forEach((t, i) => {
    const [xs, ys, zs] = [0, 1, 2].map((d) => t.trajectory.xyz.map((p) => p[d]));
    const label = `Trace ${t.k + 1} (${t.correct ? "correct" : "wrong"}: ${data.classes[t.final]})`;
    plots.push({
      type: "scatter3d", mode: "lines", showlegend: false, x: xs, y: ys, z: zs,
      line: { width: 5, color: t.trajectory.p_final, colorscale, cmin: 0, cmax: 1 },
      hovertemplate: `${escapeHtml(label)}<br>token %{text}<extra></extra>`, text: t.trajectory.pos,
    });
    plots.push({
      type: "scatter3d", mode: "markers", showlegend: false, x: [xs.at(-1)], y: [ys.at(-1)], z: [zs.at(-1)],
      marker: { size: 6, color: t.correct ? v("--a0") : v("--a1"), symbol: SYMBOLS[i % SYMBOLS.length][0] }, hoverinfo: "skip",
    });
  });
  const axis = { showgrid: true, gridcolor: v("--rule"), zeroline: false, showticklabels: false, title: "" };
  probe.remove();
  window.Plotly.newPlot(holder, plots, {
    paper_bgcolor: "rgba(0,0,0,0)", margin: { l: 0, r: 0, t: 0, b: 0 },
    font: { family: getComputedStyle(document.documentElement).getPropertyValue("--sans").trim(), color: v("--ink-2") },
    scene: { xaxis: axis, yaxis: axis, zaxis: axis, camera: { eye: { x: 1.5, y: 1.3, z: 0.8 } } },
  }, { displaylogo: false, responsive: true });
  const legend = app.querySelector("#latent-legend");
  legend.innerHTML = traces.map((t, i) => `<span><b style="color:${t.correct ? "var(--a0)" : "var(--a1)"}">${SYMBOLS[i % SYMBOLS.length][1]}</b>
    Trace ${t.k + 1}, ${t.correct ? "correct" : "wrong"}: ${tex(data.classes[t.final])}</span>`).join("") +
    `<span><i class="swatch" style="background:linear-gradient(90deg,var(--a1),var(--a3),var(--a0))"></i>share of futures reaching the trace's answer, 0 to 100%</span>`;
  typeset(legend);
  app.querySelector("#latent-note").textContent =
    `Layer ${traces[0].trajectory.layer}, every ${traces[0].trajectory.pos[1] - traces[0].trajectory.pos[0]}th token, averaged over the previous ${traces[0].trajectory.smooth ?? 1} tokens. ` +
    `Symbols mark where each path ends. Final answers reached by ${fmtPct(traces.filter((t) => t.correct).length / traces.length)} of these traces are correct.`;
}
