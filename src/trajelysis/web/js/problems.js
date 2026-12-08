// The run's problems: a table of all of them, and a page per problem that shows one trace at a time, in one
// of three views: its futures cut by cut, its full text, or its path through hidden states.

import { key, river, sparkline } from "./charts.js";
import {
  CLOCKS, PHASES, chip, classColor, classOrder, dollarMath, escapeHtml, int, loadItem, median, pct, setKeys, showTip, tex, typeset,
} from "./util.js";

// Where a problem comes from: its subject and level, its category, or its contest read off the id.
function source(item) {
  const m = item.meta || {};
  if (m.subject) return `${m.subject}${m.level ? `, level ${m.level}` : ""}`;
  if (m.category) return `${m.category[0].toUpperCase()}${m.category.slice(1)}`;
  const contest = /^(aime|amc)(\d+)/i.exec(item.id);
  if (contest) return `${contest[1].toUpperCase()} ${contest[2].length === 2 ? `20${contest[2]}` : contest[2]}`;
  return "";
}

/* ---------- the table of problems ---------- */

const list = { query: "", filter: "all", sort: "index", dir: 1 };

const FILTERS = [
  ["all", "All problems", () => true],
  ["wrong", "A trace is wrong", (it) => it.traces.some((t) => t.correct === false)],
  ["split", "Traces disagree", (it) => new Set(it.traces.map((t) => t.final)).size > 1],
  ["forks", "A trace forks", (it) => it.traces.some((t) => t.forks > 0)],
];

export function renderProblems(main, { ix }) {
  const rows = ix.items.map((it, index) => ({
    it, index,
    correct: it.traces.filter((t) => t.correct).length / it.traces.length,
    settle: median(it.traces.map((t) => t.clocks.behavior)),
    forks: it.traces.reduce((s, t) => s + t.forks, 0),
  }));
  main.innerHTML = `
    <article class="page wide">
      <h1>${int(ix.items.length)} problems, ${int(ix.summary.n_traces)} traces</h1>
      <p class="lede">Open a problem to read its traces one cut at a time. The small lines show each trace's commitment, the share of
        its futures that reach its own final answer, from the first cut to the last; the grey rule marks the ${pct(ix.summary.commit_threshold)} threshold for settling.</p>
      <div class="filters">
        <input type="search" id="problem-search" placeholder="Search the problems" aria-label="Search the problems">
        <select id="problem-filter" aria-label="Show">${FILTERS.map(([k, name]) => `<option value="${k}">${name}</option>`).join("")}</select>
        <span class="count" aria-live="polite"></span>
      </div>
      <div class="scroll"><table class="data problems">
        <thead><tr><th data-sort="index">No.</th><th class="text">Problem</th><th class="text optional">Source</th>
          <th data-sort="correct">Correct</th><th data-sort="settle">Settles at</th><th data-sort="forks">Forks</th><th class="text optional">Commitment</th></tr></thead>
        <tbody></tbody>
      </table></div>
    </article>`;
  const search = main.querySelector("#problem-search"), filter = main.querySelector("#problem-filter");
  const body = main.querySelector("tbody"), count = main.querySelector(".count");
  search.value = list.query;
  filter.value = list.filter;

  const draw = () => {
    const keep = FILTERS.find(([k]) => k === list.filter)[2];
    const shown = rows.filter((r) => keep(r.it) && (!list.query || `${r.it.id} ${r.it.question}`.toLowerCase().includes(list.query)))
      .sort((a, b) => list.dir * ((a[list.sort] ?? 2) - (b[list.sort] ?? 2)));
    count.textContent = shown.length === rows.length ? "" : `${shown.length} of ${rows.length}`;
    body.replaceChildren(...shown.map(({ it, index, settle, forks }) => {
      const tr = document.createElement("tr");
      const href = `#/${ix.id}/problem/${encodeURIComponent(it.id)}`;
      const k = it.traces.filter((t) => t.correct).length;
      tr.innerHTML = `<td>${index + 1}</td><td class="q"><a href="${href}">${escapeHtml(it.question)}</a></td><td class="text src optional">${escapeHtml(source(it))}</td>
        <td><span class="marks">${it.traces.map((t) => `<i class="${t.correct ? "ok" : "no"}"></i>`).join("")}</span>${k}/${it.traces.length}</td>
        <td>${pct(settle)}</td><td>${forks || ""}</td><td class="text optional"></td>`;
      tr.lastElementChild.append(sparkline(it.traces.map((t) => ({ fracs: t.frac, values: t.p_final, color: t.correct ? "var(--ans0)" : "var(--ans1)" }))));
      tr.addEventListener("click", (e) => { if (!e.target.closest("a")) location.hash = href; });
      return tr;
    }));
    if (!shown.length) body.innerHTML = `<tr><td colspan="7" class="empty">No problem matches.</td></tr>`;
    main.querySelectorAll("th[data-sort]").forEach((th) => {
      th.setAttribute("aria-sort", th.dataset.sort === list.sort ? (list.dir > 0 ? "ascending" : "descending") : "none");
    });
    typeset(body, { inline: true, dollars: dollarMath(ix) });
  };
  search.addEventListener("input", () => { list.query = search.value.toLowerCase(); draw(); });
  filter.addEventListener("change", () => { list.filter = filter.value; draw(); });
  main.querySelectorAll("th[data-sort]").forEach((th) => th.addEventListener("click", () => {
    list.dir = list.sort === th.dataset.sort ? -list.dir : th.dataset.sort === "index" ? 1 : -1;
    list.sort = th.dataset.sort;
    draw();
  }));
  draw();
}

/* ---------- one problem ---------- */

const MODES = [["futures", "Futures"], ["text", "Full text"], ["latent", "Hidden states"]];
const chosenCut = new Map();  // the cut last shown for each trace, kept across views

export async function renderProblem(main, { ix }, [itemId, k = "0", mode = "futures"]) {
  const n = Math.max(0, ix.items.findIndex((e) => e.id === itemId));
  const entry = ix.items[n];
  const data = await loadItem(ix, entry);
  const trace = data.traces.find((t) => String(t.k) === String(k)) || data.traces[0];
  const color = classColor(data.classes), order = classOrder(data.classes, data.traces);
  const base = `#/${ix.id}/problem/${encodeURIComponent(entry.id)}`;
  const neighbour = (i) => ix.items[i] && `#/${ix.id}/problem/${encodeURIComponent(ix.items[i].id)}/0/${mode}`;
  const hasLatent = data.traces.some((t) => t.trajectory);
  if (mode === "latent" && !hasLatent) mode = "futures";
  const correct = data.traces.filter((t) => t.correct).length;

  main.innerHTML = `
    <article class="page problem">
      <nav class="crumbs" aria-label="Problems">
        <a href="#/${ix.id}/problems">Problems</a><span>Problem ${n + 1} of ${ix.items.length}${source(entry) ? `, ${escapeHtml(source(entry))}` : ""}</span>
        <span class="step">${neighbour(n - 1) ? `<a href="${neighbour(n - 1)}">Previous problem</a>` : ""}${neighbour(n + 1) ? `<a href="${neighbour(n + 1)}">Next problem</a>` : ""}</span>
      </nav>
      <div class="question">${escapeHtml(data.item.question)}</div>
      <p class="meta">${data.gold !== null && data.gold !== undefined ? `Reference answer ${chip(data.classes[data.gold], color(data.gold))}. ` : ""}${correct} of ${data.traces.length} traces reach it.</p>
      <div class="toolbar">
        <div class="tabs" role="tablist" aria-label="Trace">${data.traces.map((t) => `
          <a role="tab" href="${base}/${t.k}/${mode}" aria-selected="${t === trace}" aria-label="Trace ${t.k + 1}, ${t.correct ? "correct" : "wrong"}">Trace ${t.k + 1} ${chip(data.classes[t.final], color(t.final))}</a>`).join("")}
        </div>
        <div class="tabs modes" role="tablist" aria-label="View">${MODES.filter(([m]) => m !== "latent" || hasLatent).map(([m, name]) => `
          <a role="tab" href="${base}/${trace.k}/${m}" aria-selected="${m === mode}">${name}</a>`).join("")}
        </div>
      </div>
      <div class="view"></div>
    </article>`;
  typeset(main.querySelector(".question"), { dollars: dollarMath(ix) });
  const box = main.querySelector(".view");
  const ctx = { ix, data, trace, color, order, base };
  if (mode === "text") fullText(box, ctx);
  else if (mode === "latent") hiddenStates(box, ctx);
  else futures(box, ctx);
}

const cutPlace = (trace, i) => {
  const pos = trace.cuts[i].pos;
  return pos === 0 ? "before any reasoning" : `after ${int(pos)} reasoning tokens, ${pct(pos / (trace.span_end || 1))} of the way`;
};

function futures(box, { ix, data, trace, color, order }) {
  const id = `${data.item.id}/${trace.k}`;
  const last = trace.cuts.length - 1;
  let cut = Math.min(chosenCut.get(id) ?? trace.clocks.behavior?.cut ?? 0, last);
  const hasForecast = trace.cuts[0].latent_p_final !== undefined;
  box.innerHTML = `
    <figure class="fig">
      <div class="river-box"></div>
      <figcaption>Bands: the share of the ${ix.run.samples} futures resampled at each cut that reach each answer, among those that finish
        within the token budget. Rings: the share of forced
        answers that give the final one.${hasForecast ? " Dashed: the hidden-state forecast of the bands' final-answer share." : ""}
        Rules: the clocks. Click the chart, or press the left and right arrow keys, to move between cuts.</figcaption>
    </figure>
    <section class="cut" aria-live="polite"></section>`;
  const chart = box.querySelector(".river-box");
  chart.after(key([
    ...order.filter((c) => trace.cuts.some((k) => k.dist[c] > 0))
      .map((c) => ({ label: `${tex(data.classes[c])}${c === data.gold ? " (reference)" : ""}`, color: color(c), shape: "box" })),
    { label: "Forced answer", color: "var(--ink)", shape: "ring" },
    ...(hasForecast ? [{ label: "Forecast", color: "var(--predicted)", dash: true }] : []),
    ...(trace.forks.some((f) => f.significant) ? [{ label: "Fork", color: "var(--ink)", shape: "fork" }] : []),
    ...(trace.cuts.some((k) => k.dist.every((v) => !v)) ? [{ label: "No future finished", color: "", shape: "hatch" }] : []),
  ]));
  const panel = box.querySelector(".cut");

  const hover = (e, i) => {
    if (!e) return showTip(null);
    const k = trace.cuts[i];
    showTip(e, `<b>Cut ${i + 1}</b>, ${cutPlace(trace, i)}<br>${order.filter((c) => k.dist[c] > 0).slice(0, 4)
      .map((c) => `${tex(data.classes[c])}: ${pct(k.dist[c])}`).join("<br>")}`);
  };

  const select = (i) => {
    cut = Math.max(0, Math.min(last, i));
    chosenCut.set(id, cut);
    river(chart, trace, { color, order, cut, onCut: select, onHover: hover });
    drawCut();
  };

  function drawCut() {
    const k = trace.cuts[cut];
    const phase = PHASES.find(([p]) => p === trace.phases?.[cut]);
    const fork = cut > 0 ? trace.forks[cut - 1] : null;
    const written = cut > 0 ? trace.text.slice(trace.cuts[cut - 1].char, k.char) : "";
    const rows = order.filter((c) => k.dist[c] > 0 || k.forced_dist[c] > 0);
    const bar = (v, c) => `<span class="minibar"><i style="width:${v * 100}%;background:${color(c)}"></i></span>${pct(v)}`;
    const groups = order.map((c) => [c, k.heads.filter((h) => h.cls === c)]).filter(([, hs]) => hs.length);
    const fired = CLOCKS.filter(([c]) => trace.clocks[c] && trace.clocks[c].cut <= cut).map(([, name]) => name);
    panel.innerHTML = `
      <header class="cut-head">
        <div>
          <h2>Cut ${cut + 1} of ${last + 1}</h2>
          <p>${cutPlace(trace, cut)[0].toUpperCase()}${cutPlace(trace, cut).slice(1)}.
            ${phase ? `Phase <span class="phase"><i class="ph-${phase[0]}"></i>${phase[1]}</span>.` : ""}
            ${fired.length ? `Clocks fired: ${fired.join(", ")}.` : "No clock has fired."}</p>
        </div>
        <div class="step"><button type="button" data-step="-1" ${cut === 0 ? "disabled" : ""}>Previous cut</button>
          <button type="button" data-step="1" ${cut === last ? "disabled" : ""}>Next cut</button></div>
      </header>
      <div class="cut-grid">
        <section>
          <h3>${cut === 0 ? "Written so far" : `Written since cut ${cut}`}</h3>
          ${fork?.significant ? `<p class="fork-note">The futures change beyond sampling noise in this step (${escapeHtml(fork.type)}).</p>` : ""}
          <div class="trace-text">${written ? escapeHtml(written) : `<span class="empty">Nothing yet.</span>`}</div>
          ${cut === last ? `<h3>Then the answer</h3><div class="trace-text">${escapeHtml(trace.text.slice(k.char))}</div>` : ""}
        </section>
        <section>
          <h3>What the model does from here</h3>
          <table class="data readout"><thead><tr><th>Answer</th><th>Futures</th><th>Forced</th></tr></thead>
            <tbody>${rows.map((c) => `<tr><td>${chip(data.classes[c], color(c))}${c === trace.final ? " <small>final</small>" : ""}</td>
              <td>${bar(k.dist[c] || 0, c)}</td><td>${bar(k.forced_dist[c] || 0, c)}</td></tr>`).join("")}</tbody></table>
          ${k.no_answer > 0 ? `<p class="note">${Math.round(k.no_answer * ix.run.samples)} of ${ix.run.samples} futures ran out of tokens before answering; the shares count the rest.</p>` : ""}
          ${k.latent_p_final !== undefined ? `<p class="note">The hidden-state forecast puts ${pct(k.latent_p_final)} of futures on the final answer.</p>` : ""}
          <details><summary>Read the ${k.heads.length} sampled continuations</summary>
            ${groups.map(([c, hs]) => `<div class="heads"><p>${chip(data.classes[c], color(c))} ${hs.length} of ${k.heads.length}</p>
              ${hs.slice(0, 3).map((h) => `<blockquote style="--c:${color(c)}">${escapeHtml(h.text.trim())}… <small>${int(h.len)} more tokens</small></blockquote>`).join("")}</div>`).join("")}
          </details>
        </section>
      </div>`;
    panel.querySelectorAll("[data-step]").forEach((b) => b.addEventListener("click", () => select(cut + Number(b.dataset.step))));
    panel.querySelectorAll(".trace-text").forEach((t) => typeset(t, { dollars: false }));
  }

  setKeys({ ArrowLeft: () => select(cut - 1), ArrowRight: () => select(cut + 1) });
  select(cut);
}

function fullText(box, { data, trace, base }) {
  const cuts = trace.cuts;
  const id = `${data.item.id}/${trace.k}`;
  const parts = [];
  if (cuts[0].char > 0) parts.push(`<div class="seg">${escapeHtml(trace.text.slice(0, cuts[0].char))}</div>`);
  cuts.forEach((k, i) => {
    const stop = i + 1 < cuts.length ? cuts[i + 1].char : trace.span_end_char ?? trace.text.length;
    const phase = trace.phases?.[i];
    parts.push(`<button type="button" class="cut-mark" data-cut="${i}">Cut ${i + 1}: ${pct(k.p_final)} of futures on the final answer</button>
      <div class="seg ph-line-${phase}">${escapeHtml(trace.text.slice(k.char, stop))}</div>`);
  });
  const tail = trace.text.slice(trace.span_end_char ?? trace.text.length);
  box.innerHTML = `
    <p class="lede">The whole trace, split at its cuts. The rule beside each stretch shows its phase; open a cut to see its futures.</p>
    ${key(PHASES.map(([, name, color]) => ({ label: name, color, shape: "box" }))).outerHTML}
    <div class="full-text">${parts.join("")}${tail.trim() ? `<p class="cut-mark static">After the reasoning</p><div class="seg">${escapeHtml(tail)}</div>` : ""}</div>`;
  box.querySelectorAll(".cut-mark[data-cut]").forEach((b) => b.addEventListener("click", () => {
    chosenCut.set(id, Number(b.dataset.cut));
    location.hash = `${base}/${trace.k}/futures`;
  }));
  typeset(box.querySelector(".full-text"), { dollars: false });
}

function hiddenStates(box, { data }) {
  const traces = data.traces.filter((t) => t.trajectory);
  box.innerHTML = `<figure class="fig"><div class="latent-stage"></div><figcaption></figcaption></figure>`;
  const stage = box.querySelector(".latent-stage");
  if (!window.Plotly) { stage.innerHTML = `<p class="empty">The 3-D plot library did not load.</p>`; return; }
  // Plotly needs concrete colours, not the theme's variables.
  const probe = stage.appendChild(document.createElement("i"));
  const css = (v) => { probe.style.color = v; return getComputedStyle(probe).color; };
  const colorscale = [[0, css("var(--ans1)")], [0.5, css("var(--written)")], [1, css("var(--ans0)")]];
  const plots = traces.flatMap((t) => {
    const [xs, ys, zs] = [0, 1, 2].map((d) => t.trajectory.xyz.map((p) => p[d]));
    const name = `Trace ${t.k + 1}, ${t.correct ? "correct" : "wrong"}`;
    return [
      { type: "scatter3d", mode: "lines", showlegend: false, x: xs, y: ys, z: zs, text: t.trajectory.pos,
        line: { width: 5, color: t.trajectory.p_final, colorscale, cmin: 0, cmax: 1 },
        hovertemplate: `${escapeHtml(name)}<br>token %{text}<extra></extra>` },
      { type: "scatter3d", mode: "markers+text", showlegend: false, x: [xs.at(-1)], y: [ys.at(-1)], z: [zs.at(-1)],
        text: [`${t.k + 1}`], textposition: "top center", textfont: { color: css("var(--ink)") },
        marker: { size: 5, color: css(t.correct ? "var(--ans0)" : "var(--ans1)") }, hoverinfo: "skip" },
    ];
  });
  const axis = { showgrid: true, gridcolor: css("var(--rule)"), zeroline: false, showticklabels: false, title: "", showbackground: false };
  probe.remove();
  window.Plotly.newPlot(stage, plots, {
    paper_bgcolor: "rgba(0,0,0,0)", margin: { l: 0, r: 0, t: 0, b: 0 },
    font: { family: getComputedStyle(document.body).fontFamily, color: css("var(--ink-2)") },
    scene: { xaxis: axis, yaxis: axis, zaxis: axis, camera: { eye: { x: 1.5, y: 1.3, z: 0.8 } } },
  }, { displaylogo: false, responsive: true });
  const t0 = traces[0].trajectory;
  box.querySelector("figcaption").innerHTML = `Each trace's hidden states at layer ${t0.layer}, every ${t0.pos[1] - t0.pos[0]}th token
    ${t0.smooth > 1 ? `averaged over the ${t0.smooth} tokens before it` : ""}, on three principal axes shared by this problem's traces. Colour:
    the share of futures that reach the trace's own final answer, from orange (none) to green (all). Numbered dots mark where each trace
    ends; green dots end correct. Drag to turn the view.`;
}
