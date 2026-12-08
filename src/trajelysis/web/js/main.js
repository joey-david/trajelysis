// Entry point: load the run bundle, route between the three views.

import { renderAtlas } from "./atlas.js";
import { renderTrace } from "./trace.js";
import { renderLatent } from "./latent.js";
import { renderCompare } from "./compare.js";

const cache = new Map();
let index = null;
let runs = [];
let runId = null;

async function json(url) {
  if (!cache.has(url)) {
    cache.set(url, fetch(url).then((r) => {
      if (!r.ok) throw new Error(`${url}: ${r.status}`);
      return r.json();
    }));
  }
  return cache.get(url);
}

export const loadItem = (entry) => json(`data/${runId}/${entry.file}`);
export const loadIndex = (id) => json(`data/${id}/index.json`);
export const allRuns = () => runs;
// "R1-Distill-1.5B, contested": the model's short name and the run's problem set.
export const runLabel = (r) => (r.label ? `${r.label}, ${r.set}` : r.id);
export const modelLabel = () => runs.find((r) => r.id === runId)?.label ?? index.run.model.split("/").at(-1);

/* ---------- shared helpers ---------- */

const NONE = "∅";

export function classColor(labels) {
  let k = 0;
  const colors = labels.map((label, i) => {
    if (label === NONE) return "var(--none)";
    if (i === 0) return "var(--a0)";
    return `var(--a${1 + (k++ % 5)})`;
  });
  return (c) => colors[c] ?? "var(--none)";
}

// Gold first, then answers by how often futures reach them, "no answer" last.
export function classOrder(labels, traces) {
  const mass = labels.map(() => 0);
  for (const t of traces) for (const cut of t.cuts) cut.dist.forEach((p, c) => (mass[c] += p));
  return labels.map((_, c) => c).sort((a, b) => {
    const rank = (c) => (c === 0 ? -1 : labels[c] === NONE ? 1 : 0);
    return rank(a) - rank(b) || mass[b] - mass[a];
  });
}

export function tex(label) {
  if (label === NONE) return "no answer";
  if (window.katex) {
    try { return window.katex.renderToString(String(label), { throwOnError: false }); } catch { /* fall through */ }
  }
  return escapeHtml(label);
}

// Typeset $...$ and \(...\) maths inside an element, if KaTeX loaded; inline sets display maths in the line too.
export function typeset(node, inline = false) {
  window.renderMathInElement?.(node, {
    delimiters: [{ left: "$$", right: "$$", display: !inline }, { left: "$", right: "$", display: false },
      { left: "\\(", right: "\\)", display: false }, { left: "\\[", right: "\\]", display: !inline }],
    throwOnError: false,
  });
}

// Questions as plain text, for places maths cannot be typeset (menus): drop delimiters, keep the symbols' names.
export const plainMath = (q) => String(q).replace(/\$|\\[[\]()]/g, "")
  .replace(/\\d?frac\{([^{}]*)\}\{([^{}]*)\}/g, "$1/$2").replace(/\\(left|right)/g, "").replace(/\\([a-zA-Z]+)/g, "$1");

export function chip(label, color) {
  return `<span class="answer-chip"><i style="background:${color}"></i>${tex(label)}</span>`;
}

export function escapeHtml(s) {
  return String(s).replace(/[&<>"]/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[ch]));
}

export const fmtPct = (v, digits = 0) => (v === null || v === undefined || !Number.isFinite(v) ? "–" : `${(v * 100).toFixed(digits)}%`);

const tip = () => document.getElementById("tooltip");
export function showTip(event, html) {
  const t = tip();
  if (!event) { t.hidden = true; return; }
  t.innerHTML = html;
  t.hidden = false;
  const pad = 14;
  const { innerWidth: w, innerHeight: h } = window;
  const r = t.getBoundingClientRect();
  t.style.left = `${Math.min(event.clientX + pad, w - r.width - 8)}px`;
  t.style.top = `${Math.min(event.clientY + pad, h - r.height - 8)}px`;
}

/* ---------- routing ---------- */

async function route() {
  const app = document.getElementById("app");
  const [view = "", ...rest] = location.hash.replace(/^#\/?/, "").split("/").map(decodeURIComponent);
  document.querySelectorAll(".views a").forEach((a) => {
    const current = (a.dataset.view === "atlas" && !view) || a.dataset.view === view;
    a.toggleAttribute("aria-current", false);
    if (current) a.setAttribute("aria-current", "page");
  });
  try {
    if (view === "trace") await renderTrace(app, index, rest);
    else if (view === "latent") await renderLatent(app, index, rest);
    else if (view === "compare") await renderCompare(app, runs);
    else await renderAtlas(app, index);
  } catch (err) {
    console.error(err);
    app.innerHTML = `<p class="empty">This view could not be drawn: ${escapeHtml(err.message)}</p>`;
  }
}

async function start() {
  try {
    runs = await json("data/runs.json");
    const wanted = new URLSearchParams(location.search).get("run");
    runId = (runs.find((r) => r.id === wanted) || runs[0]).id;
    index = await loadIndex(runId);
  } catch {
    document.getElementById("app").innerHTML =
      `<p class="empty">No run data found. Start the viewer with <code>trajelysis web runs/NAME</code> after <code>trajelysis analyze</code>.</p>`;
    return;
  }
  const r = index.run;
  const runId_ = document.getElementById("run-id");
  if (runs.length > 1) {
    runId_.innerHTML = `<label>Run <select id="run-select">${runs.map((x) =>
      `<option value="${escapeHtml(x.id)}"${x.id === runId ? " selected" : ""}>${escapeHtml(runLabel(x))}, ${x.traces} traces</option>`).join("")}</select></label>`;
    runId_.querySelector("select").addEventListener("change", async (e) => {
      // Switch runs in place: some hosts (sandboxed frames) do not allow reloading with a new query.
      runId = e.target.value;
      index = await loadIndex(runId);
      try { history.replaceState(null, "", `?run=${encodeURIComponent(runId)}${location.hash.split("/").slice(0, 2).join("/")}`); } catch {}
      document.title = `Trajelysis: ${index.run.name}`;
      route();
    });
    document.querySelector('.views a[data-view="compare"]').hidden = false;
  } else {
    runId_.innerHTML = `<strong>${escapeHtml(r.model)}</strong><br>${escapeHtml(r.dataset || r.name)}, ${index.summary.n_traces} traces, ${r.samples} futures per cut`;
  }
  document.title = `Trajelysis: ${r.name}`;
  window.addEventListener("hashchange", route);
  let resize;
  window.addEventListener("resize", () => { clearTimeout(resize); resize = setTimeout(route, 200); });
  route();
}

start();
