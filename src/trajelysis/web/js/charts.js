// Small SVG toolkit: scales, axes and the charts Trajelysis draws.

const NS = "http://www.w3.org/2000/svg";

export function el(tag, attrs = {}, children = []) {
  const node = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) if (v !== undefined && v !== null) node.setAttribute(k, v);
  for (const child of [].concat(children)) if (child) node.append(child);
  return node;
}

export function text(x, y, content, attrs = {}) {
  const node = el("text", { x, y, ...attrs });
  node.textContent = content;
  return node;
}

export const scale = (d0, d1, r0, r1) => {
  const f = (v) => r0 + ((v - d0) / (d1 - d0 || 1)) * (r1 - r0);
  f.invert = (p) => d0 + ((p - r0) / (r1 - r0 || 1)) * (d1 - d0);
  return f;
};

export function frame(container, width, height, margin) {
  container.replaceChildren();
  const svg = el("svg", { viewBox: `0 0 ${width} ${height}`, role: "img" });
  container.append(svg);
  return {
    svg,
    x0: margin.left, x1: width - margin.right,
    y0: height - margin.bottom, y1: margin.top,
  };
}

export function axisX(f, x, ticks, fmt, label) {
  const g = el("g", { class: "axis" });
  g.append(el("line", { x1: f.x0, x2: f.x1, y1: f.y0, y2: f.y0 }));
  // On narrow charts, label every other tick so labels never collide.
  const step = ticks.length > 1 && Math.abs(x(ticks[1]) - x(ticks[0])) < 48 ? 2 : 1;
  ticks.forEach((t, i) => {
    g.append(el("line", { x1: x(t), x2: x(t), y1: f.y0, y2: f.y0 + 4 }));
    if (i % step === 0) g.append(text(x(t), f.y0 + 17, fmt(t), { "text-anchor": "middle" }));
  });
  if (label) g.append(text((f.x0 + f.x1) / 2, f.y0 + 36, label, { class: "axis-title", "text-anchor": "middle" }));
  f.svg.append(g);
}

export function axisY(f, y, ticks, fmt, label, grid = true) {
  const g = el("g", { class: "axis" });
  for (const t of ticks) {
    if (grid) g.append(el("line", { class: "gridline", x1: f.x0, x2: f.x1, y1: y(t), y2: y(t) }));
    g.append(text(f.x0 - 8, y(t) + 4, fmt(t), { "text-anchor": "end" }));
  }
  if (label) g.append(text(f.x0 - 44, (f.y0 + f.y1) / 2, label, {
    class: "axis-title", "text-anchor": "middle", transform: `rotate(-90 ${f.x0 - 44} ${(f.y0 + f.y1) / 2})`,
  }));
  f.svg.append(g);
}

export const path = (points) =>
  points.filter(([, y]) => y !== null && Number.isFinite(y)).map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(1)},${y.toFixed(1)}`).join("");

export const pct = (v) => `${Math.round(v * 100)}%`;

// A tiny inline line for lists: values in [0, 1] against positions in [0, 1].
export function sparkline(fracs, values, color, width = 92, height = 22) {
  const x = scale(0, 1, 1, width - 1), y = scale(0, 1, height - 2, 2);
  const svg = el("svg", { viewBox: `0 0 ${width} ${height}`, "aria-hidden": "true" });
  svg.append(el("line", { x1: 0, x2: width, y1: y(0.8), y2: y(0.8), stroke: "var(--rule-2)", "stroke-dasharray": "2 2" }));
  svg.append(el("path", { d: path(fracs.map((f, i) => [x(f), y(values[i])])), fill: "none", stroke: color, "stroke-width": 1.6 }));
  return svg;
}

/* The futures river: the share of resampled continuations reaching each
   answer, stacked over token time, with the decision clocks drawn on top. */
export function river(container, trace, opts) {
  const { classColor, classOrder, onCut, activeCut, clockLabels, height = 300 } = opts;
  const width = Math.max(340, container.clientWidth || 900);
  const f = frame(container, width, height, { top: 34, right: 16, bottom: 44, left: 52 });
  const cuts = trace.cuts;
  const end = trace.span_end || 1;
  const x = scale(0, end, f.x0, f.x1);
  const y = scale(0, 1, f.y0, f.y1);
  f.svg.classList.add("river");
  f.svg.setAttribute("aria-label", "Share of resampled continuations reaching each answer, across the reasoning");

  axisY(f, y, [0, 0.25, 0.5, 0.75, 1], pct, "Futures", false);
  const ticks = niceTicks(0, end, 6);
  axisX(f, x, ticks, (t) => (t >= 1000 ? `${(t / 1000).toFixed(t % 1000 ? 1 : 0)}k` : t), "Reasoning tokens");

  // Stack classes bottom-up in the given order; interpolate linearly between cuts.
  const base = cuts.map(() => 0);
  const bands = el("g");
  for (const c of classOrder) {
    const lower = base.slice();
    const upper = cuts.map((cut, i) => (base[i] += cut.dist[c] || 0));
    if (upper.every((u, i) => u - lower[i] < 1e-6)) continue;
    const top = cuts.map((cut, i) => [x(cut.pos), y(upper[i])]);
    const bottom = cuts.map((cut, i) => [x(cut.pos), y(lower[i])]).reverse();
    const d = path(top) + path(bottom).replace(/^M/, "L") + "Z";
    const band = el("path", { d, fill: classColor(c), class: "band", "data-class": c });
    bands.append(band);
  }
  f.svg.append(bands);

  for (const cut of cuts) f.svg.append(el("line", { class: "cut-tick", x1: x(cut.pos), x2: x(cut.pos), y1: f.y0, y2: f.y1 }));

  // Forced-answer readout: share of forced answers equal to the final answer.
  for (const cut of cuts) {
    const v = cut.forced_dist[trace.final] ?? 0;
    f.svg.append(el("circle", { class: "forced-dot", cx: x(cut.pos), cy: y(v), r: 3.2 }));
  }
  // Hidden-state forecast of commitment to the final answer.
  if (cuts[0].latent_p_final !== undefined) {
    f.svg.append(el("path", { class: "forecast", d: path(cuts.map((cut) => [x(cut.pos), y(cut.latent_p_final)])) }));
  }

  // Significant forks: a small notch above the plot between the two cuts.
  for (const fork of trace.forks.filter((k) => k.significant)) {
    const mid = (x(cuts[fork.from].pos) + x(cuts[fork.from + 1].pos)) / 2;
    f.svg.append(el("path", { class: "fork-mark", d: `M${mid - 5},${f.y1 - 14} L${mid + 5},${f.y1 - 14} L${mid},${f.y1 - 6}Z` }));
  }

  // Clocks: vertical rules with labels, staggered so they never collide.
  const placed = [];
  for (const [key, label] of clockLabels) {
    const clock = trace.clocks[key];
    if (!clock) continue;
    const cx = x(clock.pos);
    let row = 0;
    while (placed.some((p) => p.row === row && Math.abs(p.x - cx) < 70)) row++;
    placed.push({ x: cx, row });
    const g = el("g", { class: `clock ${label.toLowerCase()}` });
    g.append(el("line", { x1: cx, x2: cx, y1: f.y0, y2: f.y1 - 2 - row * 13 }));
    // Near the right edge, set the label to the left of its rule.
    const right = cx > f.x1 - 70;
    g.append(text(right ? cx - 4 : cx + 4, f.y1 - 4 - row * 13, label, { "text-anchor": right ? "end" : "start" }));
    f.svg.append(g);
  }

  if (activeCut !== undefined && activeCut !== null && cuts[activeCut]) {
    const ax = x(cuts[activeCut].pos);
    f.svg.append(el("line", { class: "active-cut", x1: ax, x2: ax, y1: f.y0 + 6, y2: f.y1 }));
    f.svg.append(el("path", { class: "active-cut-head", d: `M${ax - 5},${f.y0 + 12} L${ax + 5},${f.y0 + 12} L${ax},${f.y0 + 5}Z` }));
  }

  // Hit areas: each cut owns the span up to the next one.
  cuts.forEach((cut, i) => {
    const a = i ? (x(cuts[i - 1].pos) + x(cut.pos)) / 2 : f.x0;
    const b = i < cuts.length - 1 ? (x(cut.pos) + x(cuts[i + 1].pos)) / 2 : f.x1;
    const hit = el("rect", { class: "cut-hit", x: a, y: f.y1, width: Math.max(b - a, 1), height: f.y0 - f.y1, "data-cut": i });
    hit.addEventListener("click", () => onCut?.(i));
    hit.addEventListener("mousemove", (e) => opts.onHover?.(e, i));
    hit.addEventListener("mouseleave", () => opts.onHover?.(null));
    f.svg.append(hit);
  });
  return f;
}

// Token entropy under the river: a seismograph of local uncertainty.
export function seismograph(container, trace, height = 70) {
  const width = Math.max(340, container.clientWidth || 900);
  const f = frame(container, width, height, { top: 6, right: 16, bottom: 18, left: 52 });
  const pts = trace.token_entropy || [];
  if (!pts.length) return;
  const x = scale(0, trace.span_end || 1, f.x0, f.x1);
  const max = Math.max(1, ...pts.map((p) => p[1]));
  const y = scale(0, max, f.y0, f.y1);
  const d = pts.filter((p) => p[0] <= trace.span_end).map(([i, v]) => `M${x(i).toFixed(1)},${f.y0}V${y(v).toFixed(1)}`).join("");
  f.svg.append(el("path", { d, stroke: "var(--ink-3)", "stroke-width": 1, fill: "none" }));
  f.svg.append(text(f.x0 - 8, f.y1 + 10, "Token", { class: "mark-label", "text-anchor": "end" }));
  f.svg.append(text(f.x0 - 8, f.y1 + 23, "entropy", { class: "mark-label", "text-anchor": "end" }));
}

export function niceTicks(a, b, n) {
  const span = b - a;
  const step = Math.pow(10, Math.floor(Math.log10(span / n)));
  const err = (n / span) * step;
  const mult = err <= 0.15 ? 10 : err <= 0.35 ? 5 : err <= 0.75 ? 2 : 1;
  const s = step * mult;
  const out = [];
  for (let t = Math.ceil(a / s) * s; t <= b + 1e-9; t += s) out.push(Math.round(t * 1e6) / 1e6);
  return out;
}

/* Mean curves against the fraction of reasoning done. */
export function curves(container, series, opts = {}) {
  const width = Math.max(340, container.clientWidth || 760);
  const height = opts.height || 300;
  const f = frame(container, width, height, { top: 16, right: 20, bottom: 48, left: 56 });
  const x = scale(0, 1, f.x0, f.x1);
  const y = scale(opts.yMin ?? 0, opts.yMax ?? 1, f.y0, f.y1);
  axisY(f, y, opts.yTicks || [0, 0.25, 0.5, 0.75, 1], opts.yFmt || pct, opts.yLabel);
  axisX(f, x, [0, 0.2, 0.4, 0.6, 0.8, 1], pct, opts.xLabel || "Share of reasoning done");
  for (const s of series) {
    const n = s.values.length;
    const pts = s.values.map((v, i) => [x((i + 0.5) / n), v === null ? null : y(v)]);
    f.svg.append(el("path", { d: path(pts), fill: "none", stroke: s.color, "stroke-width": s.width || 2.2, "stroke-dasharray": s.dash }));
    for (const [px, py] of pts) if (py !== null) f.svg.append(el("circle", { cx: px, cy: py, r: 2.6, fill: s.color }));
  }
  return f;
}

export function layerProfile(container, series, opts) {
  const width = Math.max(340, container.clientWidth || 760);
  const f = frame(container, width, 300, { top: 16, right: 20, bottom: 48, left: 56 });
  const n = opts.layers;
  const x = scale(0, n - 1, f.x0, f.x1);
  const y = scale(opts.yMin, 1, f.y0, f.y1);
  axisY(f, y, niceTicks(opts.yMin, 1, 5), (v) => v.toFixed(1), opts.yLabel);
  axisX(f, x, niceTicks(0, n - 1, 8), (v) => v, "Layer");
  for (const h of (opts.hlines || []).filter((h) => Number.isFinite(h.value))) {
    f.svg.append(el("line", { x1: f.x0, x2: f.x1, y1: y(h.value), y2: y(h.value), stroke: h.color, "stroke-dasharray": h.dash || "4 3", "stroke-width": 1.4 }));
    f.svg.append(text(f.x1, y(h.value) - 5, h.label, { class: "mark-label", "text-anchor": "end", fill: h.color }));
  }
  for (const s of series) {
    const pts = s.values.map((v, i) => [x(i), Number.isFinite(v) ? y(Math.max(v, opts.yMin)) : null]);
    f.svg.append(el("path", { d: path(pts), fill: "none", stroke: s.color, "stroke-width": 2.2, "stroke-dasharray": s.dash }));
  }
  return f;
}

/* General x/y lines; each series is {xs, ys, color, dash, label}. */
export function lines(container, series, opts = {}) {
  const width = Math.max(340, container.clientWidth || 760);
  const f = frame(container, width, opts.height || 280, { top: 16, right: 20, bottom: 48, left: 56 });
  const [xMin, xMax] = opts.x || [0, 1];
  const [yMin, yMax] = opts.y || [0, 1];
  const x = scale(xMin, xMax, f.x0, f.x1), y = scale(yMin, yMax, f.y0, f.y1);
  axisY(f, y, opts.yTicks || niceTicks(yMin, yMax, 5), opts.yFmt || pct, opts.yLabel);
  axisX(f, x, opts.xTicks || niceTicks(xMin, xMax, 5), opts.xFmt || pct, opts.xLabel);
  for (const s of series) {
    const pts = s.xs.map((v, i) => [x(v), Number.isFinite(s.ys[i]) ? y(Math.max(yMin, Math.min(yMax, s.ys[i]))) : null]);
    f.svg.append(el("path", { d: path(pts), fill: "none", stroke: s.color, "stroke-width": s.width || 2.2, "stroke-dasharray": s.dash }));
  }
  return f;
}

export const PHASES = [
  ["undecided", "Undecided", "var(--phase-undecided)", "futures not settled, forced answer not the final one"],
  ["tentative", "Tentative", "var(--phase-tentative)", "a forced answer already gives the final answer, but the futures have not settled"],
  ["computing", "Computing", "var(--phase-computing)", "futures have settled on the final answer, but a forced answer does not give it yet"],
  ["performative", "Performative", "var(--phase-performative)", "futures have settled and a forced answer already gives the final answer"],
];

// What each stretch of reasoning is doing, aligned under the river.
export function phaseStrip(container, trace, height = 30) {
  const width = Math.max(340, container.clientWidth || 900);
  const f = frame(container, width, height, { top: 4, right: 16, bottom: 8, left: 52 });
  const x = scale(0, trace.span_end || 1, f.x0, f.x1);
  const color = Object.fromEntries(PHASES.map(([k, , c]) => [k, c]));
  trace.cuts.forEach((cut, i) => {
    const end = i + 1 < trace.cuts.length ? trace.cuts[i + 1].pos : trace.span_end;
    if (end <= cut.pos) return;
    f.svg.append(el("rect", { x: x(cut.pos), y: f.y1, width: Math.max(x(end) - x(cut.pos) - 1, 0.5), height: f.y0 - f.y1,
      fill: color[trace.phases[i]], rx: 2 }));
  });
  f.svg.append(text(f.x0 - 8, (f.y0 + f.y1) / 2 + 4, "Phase", { class: "mark-label", "text-anchor": "end" }));
}

// One stacked bar per group: share of reasoning tokens in each phase.
export function phaseBars(container, groups) {
  const width = Math.max(340, container.clientWidth || 760);
  // Left margin fits the longest label (about 6.5 px per character at the label size).
  const left = Math.min(180, 16 + 6.5 * Math.max(...groups.map(([label]) => label.length)));
  const rowH = 34, f = frame(container, width, groups.length * (rowH + 14) + 30, { top: 6, right: 20, bottom: 24, left });
  const x = scale(0, 1, f.x0, f.x1);
  groups.forEach(([label, shares], i) => {
    const y = f.y1 + i * (rowH + 14);
    f.svg.append(text(f.x0 - 10, y + rowH / 2 + 4, label, { class: "axis-title", "text-anchor": "end" }));
    let acc = 0;
    for (const [key, , color] of PHASES) {
      const w = shares[key] || 0;
      if (w > 0) {
        f.svg.append(el("rect", { x: x(acc), y, width: Math.max(x(acc + w) - x(acc) - 1, 0.5), height: rowH, fill: color, rx: 3 }));
        if (w > 0.06) f.svg.append(text(x(acc + w / 2), y + rowH / 2 + 4, pct(w), { "text-anchor": "middle", class: `bar-label ${key}` }));
      }
      acc += w;
    }
  });
  const g = el("g", { class: "axis" });
  for (const t of [0, 0.25, 0.5, 0.75, 1]) g.append(text(x(t), f.y0 + 16, pct(t), { "text-anchor": "middle" }));
  f.svg.append(g);
}
