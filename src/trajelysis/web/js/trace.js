// Traces view: pick an item, read one trace against its futures river.

import { PHASES, phaseStrip, river, seismograph, sparkline } from "./charts.js";
import { loadItem, classColor, classOrder, chip, tex, escapeHtml, fmtPct, showTip, typeset } from "./main.js";

export const CLOCKS = [
  ["behavior", "Settled", "from here on, at least {θ} of resampled futures reach the final answer"],
  ["text", "Written", "the text first declares the final answer as the answer (\u201cthe answer is a\u201d, \\boxed{a})"],
  ["forced", "Forced", "asked to answer at once, the model gives the final answer, and keeps doing so"],
  ["latent", "Predicted", "a probe on hidden states forecasts that the answer has settled"],
];

const state = { query: "", filter: "all", sort: "default", cut: null, scrollTop: 0 };

function itemFilter(entry) {
  if (state.query && !(`${entry.id} ${entry.question}`.toLowerCase().includes(state.query))) return false;
  const correct = entry.traces.map((t) => t.correct);
  if (state.filter === "wrong") return correct.includes(false);
  if (state.filter === "split") return new Set(entry.traces.map((t) => t.final)).size > 1;
  if (state.filter === "forks") return entry.traces.some((t) => t.forks > 0);
  return true;
}

const sorters = {
  default: () => 0,
  hardest: (a, b) => a.traces[0].p_gold[0] - b.traces[0].p_gold[0],
  late: (a, b) => (b.traces[0].clocks.behavior ?? 2) - (a.traces[0].clocks.behavior ?? 2),
  forks: (a, b) => b.traces.reduce((s, t) => s + t.forks, 0) - a.traces.reduce((s, t) => s + t.forks, 0),
};

function itemList(index, activeId) {
  const wrap = document.createElement("aside");
  wrap.className = "item-list";
  wrap.innerHTML = `
    <input type="search" placeholder="Search questions" aria-label="Search questions" value="${escapeHtml(state.query)}">
    <div class="filters">
      <select aria-label="Filter items">
        <option value="all">All items</option>
        <option value="wrong">Has a wrong trace</option>
        <option value="split">Traces disagree</option>
        <option value="forks">Has a fork</option>
      </select>
      <select aria-label="Sort items">
        <option value="default">Dataset order</option>
        <option value="hardest">Hardest first</option>
        <option value="late">Settles latest</option>
        <option value="forks">Most forks</option>
      </select>
    </div>
    <ul class="items"></ul>`;
  const [search, filter, sort] = wrap.querySelectorAll("input, select");
  filter.value = state.filter;
  sort.value = state.sort;
  const list = wrap.querySelector(".items");

  const draw = () => {
    list.replaceChildren();
    const entries = index.items.filter(itemFilter).sort(sorters[state.sort]);
    for (const entry of entries) {
      const li = document.createElement("li");
      const button = document.createElement("button");
      button.type = "button";
      if (entry.id === activeId) button.setAttribute("aria-current", "true");
      const acc = entry.traces.filter((t) => t.correct).length;
      button.innerHTML = `<span class="q">${escapeHtml(entry.question)}</span>
        <span class="meta">${entry.meta.level ? `Level ${entry.meta.level}, ` : ""}${acc}/${entry.traces.length} correct</span>`;
      const spark = document.createElement("span");
      spark.className = "spark";
      for (const t of entry.traces) {
        spark.append(sparkline(t.frac, t.p_final, t.correct ? "var(--a0)" : "var(--a1)"));
      }
      button.append(spark);
      button.addEventListener("click", () => {
        state.cut = null;
        location.hash = `#/trace/${encodeURIComponent(entry.id)}/0`;
      });
      li.append(button);
      list.append(li);
    }
    if (!entries.length) list.innerHTML = `<li class="empty">No items match.</li>`;
    typeset(list, true);
  };
  search.addEventListener("input", () => { state.query = search.value.toLowerCase(); draw(); });
  filter.addEventListener("change", () => { state.filter = filter.value; draw(); });
  sort.addEventListener("change", () => { state.sort = sort.value; draw(); });
  draw();
  requestAnimationFrame(() => { list.scrollTop = state.scrollTop; });
  list.addEventListener("scroll", () => { state.scrollTop = list.scrollTop; });
  return wrap;
}

export async function renderTrace(app, index, [itemId, k = "0"]) {
  const entry = index.items.find((e) => e.id === itemId) || index.items[0];
  if (!entry) { app.innerHTML = `<p class="empty">This run has no analysed traces yet.</p>`; return; }
  const data = await loadItem(entry);
  const trace = data.traces.find((t) => String(t.k) === String(k)) || data.traces[0];
  const color = classColor(data.classes);
  const order = classOrder(data.classes, data.traces);
  const theta = fmtPct(index.summary.commit_threshold);
  if (state.cut === null || state.cut >= trace.cuts.length) state.cut = trace.clocks.behavior?.cut ?? trace.cuts.length - 1;

  app.replaceChildren();
  const layout = document.createElement("div");
  layout.className = "workspace";
  layout.append(itemList(index, entry.id));
  const main = document.createElement("div");
  layout.append(main);
  app.append(layout);

  const goldLabel = data.gold !== null && data.gold !== undefined ? data.classes[data.gold] : null;
  main.innerHTML = `
    <div class="question-head">
      <p class="question">${escapeHtml(data.item.question)}</p>
      ${goldLabel !== null ? `<p class="gold">Reference ${chip(goldLabel, color(data.gold))}</p>` : ""}
    </div>
    <div class="trace-tabs" role="group" aria-label="Traces of this item"></div>
    <section class="recorder" aria-label="Futures river">
      <div class="recorder-head">
        <h2>Where the futures go</h2>
        <p>Each band is the share of ${index.run.samples} resampled continuations, cut at that point, that reach an answer.</p>
      </div>
      <div class="chart river-chart"></div>
      <div class="chart phase-chart"></div>
      <div class="chart seis-chart"></div>
      <div class="legend"></div>
      <div class="clock-readout"></div>
    </section>
    <div class="reader">
      <article class="trace-text" aria-label="Reasoning text, split at the cuts"></article>
      <aside class="futures" aria-live="polite"></aside>
    </div>`;

  typeset(main.querySelector(".question"));
  const tabs = main.querySelector(".trace-tabs");
  for (const t of data.traces) {
    const b = document.createElement("button");
    b.type = "button";
    b.setAttribute("aria-pressed", String(t === trace));
    b.innerHTML = `Trace ${t.k + 1} <span class="verdict ${t.correct ? "ok" : "bad"}">${t.correct === null ? "" : t.correct ? "correct" : "wrong"}</span> ${chip(data.classes[t.final], color(t.final))}`;
    b.addEventListener("click", () => { state.cut = null; location.hash = `#/trace/${encodeURIComponent(entry.id)}/${t.k}`; });
    tabs.append(b);
  }

  const legend = main.querySelector(".legend");
  legend.innerHTML = order
    .filter((c) => trace.cuts.some((cut) => cut.dist[c] > 0))
    .map((c) => `<span><i class="swatch" style="background:${color(c)}"></i>${tex(data.classes[c])}${c === trace.final ? " (final)" : ""}</span>`)
    .join("") +
    `<span><i class="swatch" style="background:var(--panel);border:1.5px solid var(--clock-forced);border-radius:50%"></i>Forced answer is final</span>` +
    (trace.cuts[0].latent_p_final !== undefined ? `<span style="color:var(--clock-predicted)"><i class="swatch dash"></i>Hidden-state forecast</span>` : "") +
    `<span><i class="swatch" style="background:var(--ink);clip-path:polygon(0 0,100% 0,50% 100%)"></i>Fork</span>` +
    `<span style="flex-basis:100%;height:0"></span>` + PHASES.map(([, label, color, help]) => `<span title="${help}"><i class="swatch" style="background:${color}"></i>${label}</span>`).join("");

  main.querySelector(".clock-readout").innerHTML = CLOCKS.map(([key, label, help]) => {
    const c = trace.clocks[key];
    const value = c ? `${fmtPct(c.frac)} of reasoning (token ${c.pos})` : key === "latent" && !("latent" in trace.clocks) ? "needs captured states" : "never";
    return `<span title="${escapeHtml(help.replace("{θ}", theta))}"><b>${label}</b> ${value}</span>`;
  }).join("");

  const draw = () => {
    river(main.querySelector(".river-chart"), trace, {
      classColor: color, classOrder: order, activeCut: state.cut,
      clockLabels: CLOCKS.map(([key, label]) => [key, label]),
      onCut: (i) => select(i, true),
      onHover: (e, i) => {
        if (!e) return showTip(null);
        const cut = trace.cuts[i];
        const top = order.filter((c) => cut.dist[c] > 0).slice(0, 4)
          .map((c) => `${tex(data.classes[c])} ${fmtPct(cut.dist[c])}`).join("<br>");
        showTip(e, `<b>Token ${cut.pos}</b> (${fmtPct(cut.pos / trace.span_end)})<br>${top}`);
      },
    });
    if (trace.phases) phaseStrip(main.querySelector(".phase-chart"), trace);
    seismograph(main.querySelector(".seis-chart"), trace);
  };

  const text = main.querySelector(".trace-text");
  const futures = main.querySelector(".futures");
  const settled = trace.clocks.behavior?.cut ?? Infinity;

  const before = document.createElement("span");
  before.className = "segment";
  before.dataset.cut = 0;
  before.innerHTML = `<span class="seg-meta">Before any reasoning: ${fmtPct(trace.cuts[0].p_final)} of futures reach the final answer</span>`;
  before.addEventListener("click", () => select(0, false));
  text.append(before);
  for (let i = 0; i < trace.cuts.length - 1; i++) {
    const a = trace.cuts[i], b = trace.cuts[i + 1];
    const fork = trace.forks[i];
    const span = document.createElement("span");
    span.className = `segment${fork?.significant ? " fork" : ""}${i >= settled ? " after" : ""}`;
    span.dataset.cut = i + 1;
    const change = `${fmtPct(a.p_final)} → ${fmtPct(b.p_final)}`;
    span.innerHTML = `<span class="seg-meta">${fork?.significant ? `<b>Fork (${fork.type})</b> ` : ""}Final answer reached by ${change} of futures</span>` +
      escapeHtml(trace.text.slice(a.char, b.char));
    span.addEventListener("click", () => select(i + 1, false));
    text.append(span);
  }
  const answer = document.createElement("div");
  answer.className = "answer-part";
  answer.innerHTML = `<span class="seg-meta">After the reasoning</span>${escapeHtml(trace.text.slice(trace.cuts.at(-1).char))}`;
  text.append(answer);

  function select(i, scroll) {
    state.cut = i;
    text.querySelectorAll(".segment").forEach((s) => s.classList.toggle("active", Number(s.dataset.cut) === i));
    draw();
    if (scroll) text.querySelector(`.segment[data-cut="${i}"]`)?.scrollIntoView({ block: "center", behavior: "smooth" });
    drawFutures(i);
  }

  function drawFutures(i) {
    const cut = trace.cuts[i];
    const groups = new Map();
    for (const h of cut.heads) groups.set(h.cls, [...(groups.get(h.cls) || []), h]);
    const forced = new Map();
    cut.forced_dist.forEach((p, c) => p > 0 && forced.set(c, p));
    const bar = order.filter((c) => cut.dist[c] > 0)
      .map((c) => `<i style="width:${cut.dist[c] * 100}%;background:${color(c)}"></i>`).join("");
    futures.innerHTML = `
      <h3>${i === 0 ? "Before any reasoning" : `After token ${cut.pos}`} <span class="note">(${fmtPct(cut.pos / trace.span_end)} of reasoning)</span></h3>
      <p class="sub">${cut.heads.length} continuations sampled from here.
        ${cut.latent_p_final !== undefined ? `Hidden-state forecast: ${fmtPct(cut.latent_p_final)} reach the final answer.` : ""}
        Forced to answer now: ${[...forced].map(([c, p]) => `${tex(data.classes[c])} ${fmtPct(p)}`).join(", ") || "no answer"}.</p>
      <div class="dist-bar">${bar}</div>
      ${order.filter((c) => groups.has(c)).map((c) => `
        <div class="future-group">
          <div>${chip(data.classes[c], color(c))} <span class="note">${groups.get(c).length} of ${cut.heads.length}</span></div>
          ${groups.get(c).slice(0, 3).map((h) => `<p class="future" style="border-color:${color(c)}">${escapeHtml(h.text.trim())}…<small>${h.len} more tokens</small></p>`).join("")}
        </div>`).join("")}`;
  }

  draw();
  select(state.cut, false);
}
