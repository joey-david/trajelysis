// Shared by every page: data loading, formatting, maths, answer colours, the tooltip and the arrow keys.

const cache = new Map();

export function json(url) {
  if (!cache.has(url)) {
    cache.set(url, fetch(url).then((r) => {
      if (!r.ok) throw new Error(`${url}: ${r.status}`);
      return r.json();
    }));
  }
  return cache.get(url);
}

// A run's bundle, tagged with the id its data is served under.
export async function loadIndex(id) {
  const ix = await json(`data/${id}/index.json`);
  ix.id = id;
  return ix;
}

export const loadItem = (ix, entry) => json(`data/${ix.id}/${entry.file}`);

// Maths problems write $...$ for maths; multiple-choice questions use $ for money, so only the other delimiters count.
export const dollarMath = (ix) => ix?.run.answer !== "choice";

export const traces = (ix) => ix.items.flatMap((it) => it.traces);

/* ---------- formatting ---------- */

export function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch]));
}

const finite = (v) => typeof v === "number" && Number.isFinite(v);
export const pct = (v, digits = 0) => (finite(v) ? `${(v * 100).toFixed(digits)}%` : "–");
// Typeset minus signs as minus signs, and never write "−0.00".
const round = (v, digits) => Number(v.toFixed(digits)) || 0;
export const num = (v, digits = 2) => (finite(v) ? round(v, digits).toFixed(digits).replace(/^-/, "−") : "–");
export const signed = (v, digits = 2) => {
  if (!finite(v)) return "–";
  const r = round(v, digits);
  return `${r > 0 ? "+" : r < 0 ? "−" : ""}${Math.abs(r).toFixed(digits)}`;
};
export const int = (v) => (finite(v) ? v.toLocaleString("en-US") : "–");
export const median = (values) => {
  const v = values.filter(finite).sort((a, b) => a - b);
  return v.length ? (v[(v.length - 1) >> 1] + v[v.length >> 1]) / 2 : null;
};

// "R1-Distill-1.5B, contested": the model's short name and the run's problem set.
export const runLabel = (r) => (r.label ? `${r.label}, ${r.set}` : r.id);

/* ---------- maths ---------- */

export const NONE = "∅";

export function tex(label) {
  if (label === NONE) return "no answer";
  if (window.katex) {
    try { return window.katex.renderToString(String(label), { throwOnError: false }); } catch { /* fall through */ }
  }
  return escapeHtml(label);
}

// Typeset $...$ and \(...\) maths inside an element; inline sets display maths in the line too. Pieces of a
// trace pass dollars = false: a cut can split a $...$ pair, and a stray $ would pair with the wrong one.
export function typeset(node, { inline = false, dollars = true } = {}) {
  window.renderMathInElement?.(node, {
    delimiters: [{ left: "$$", right: "$$", display: !inline }, ...(dollars ? [{ left: "$", right: "$", display: false }] : []),
      { left: "\\(", right: "\\)", display: false }, { left: "\\[", right: "\\]", display: !inline }],
    throwOnError: false,
  });
}

/* ---------- answers and clocks ---------- */

// The reference answer is always green; other answers take the next colours in turn; "no answer" is grey.
export function classColor(labels) {
  let k = 0;
  const colors = labels.map((label, i) => (label === NONE ? "var(--none)" : i === 0 ? "var(--ans0)" : `var(--ans${1 + (k++ % 5)})`));
  return (c) => colors[c] ?? "var(--none)";
}

// Reference first, then answers by how often futures reach them, "no answer" last.
export function classOrder(labels, items) {
  const mass = labels.map(() => 0);
  for (const t of items) for (const cut of t.cuts) cut.dist.forEach((p, c) => (mass[c] += p));
  return labels.map((_, c) => c).sort((a, b) => {
    const rank = (c) => (c === 0 ? -1 : labels[c] === NONE ? 1 : 0);
    return rank(a) - rank(b) || mass[b] - mass[a];
  });
}

export const chip = (label, color) => `<span class="chip"><i style="background:${color}"></i>${tex(label)}</span>`;

// The four clocks: key in the bundle, name, colour, and what it means ({θ} is the settling threshold).
export const CLOCKS = [
  ["behavior", "Settled", "var(--settled)", "from this cut on, at least {θ} of resampled futures reach the final answer"],
  ["forced", "Forced", "var(--forced)", "cut off and asked to answer at once, the model gives its final answer, and keeps doing so"],
  ["text", "Written", "var(--written)", "the text first states the final answer as its answer"],
  ["latent", "Predicted", "var(--predicted)", "a probe on hidden states forecasts that the futures have settled"],
];

export const PHASES = [
  ["undecided", "Undecided", "var(--ph-undecided)", "the futures have not settled and a forced answer is not the final one"],
  ["tentative", "Tentative", "var(--ph-tentative)", "a forced answer already gives the final answer, but the futures have not settled"],
  ["computing", "Computing", "var(--ph-computing)", "the futures have settled, but a forced answer does not give the final answer yet"],
  ["performative", "Performative", "var(--ph-performative)", "the futures have settled and a forced answer already gives the final answer"],
];

/* ---------- tooltip and keys ---------- */

export function showTip(event, html) {
  const tip = document.getElementById("tip");
  if (!event) { tip.hidden = true; return; }
  tip.innerHTML = html;
  tip.hidden = false;
  const r = tip.getBoundingClientRect();
  tip.style.left = `${Math.min(event.clientX + 14, innerWidth - r.width - 8)}px`;
  tip.style.top = `${Math.min(event.clientY + 14, innerHeight - r.height - 8)}px`;
}

// The page on screen may claim keys (a problem page steps through cuts with the arrows).
let keys = {};
export const setKeys = (map) => { keys = map; };
export const pageKeys = () => keys;
