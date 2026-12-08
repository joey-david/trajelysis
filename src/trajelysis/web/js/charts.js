// SVG charts. Every chart draws into the same frame (plot), so axes, ticks, type and labels match across
// the viewer; mount() redraws a chart whenever its box changes width.

import { CLOCKS, PHASES, escapeHtml } from "./util.js";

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

export function niceTicks(a, b, n) {
  const span = b - a || 1;
  const step = Math.pow(10, Math.floor(Math.log10(span / n)));
  const err = (n / span) * step;
  const s = step * (err <= 0.15 ? 10 : err <= 0.35 ? 5 : err <= 0.75 ? 2 : 1);
  const out = [];
  for (let t = Math.ceil(a / s) * s; t <= b + 1e-9; t += s) out.push(Math.round(t * 1e6) / 1e6);
  return out;
}

const pct = (v) => `${Math.round(v * 100)}%`;
const tokens = (t) => (t >= 1000 ? `${(t / 1000).toFixed(t % 1000 ? 1 : 0)}k` : `${t}`);
const path = (points) =>
  points.filter(([, y]) => y !== null && Number.isFinite(y)).map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(1)},${y.toFixed(1)}`).join("");
// Width of a label in the 12px chart face, near enough to reserve room for it.
const labelWidth = (s) => 6.9 * String(s).length;

// Draw now at the box's width, and again whenever that width changes.
export function mount(box, draw) {
  box.observer?.disconnect();  // a redraw with new options replaces the old one
  let width = 0;
  box.observer = new ResizeObserver(() => {
    const w = Math.floor(box.clientWidth);
    if (w > 0 && w !== width) { width = w; draw(w); }
  });
  box.observer.observe(box);
}

/* The frame: a left axis (or named rows), a bottom axis with outward ticks, faint gridlines, and room
   on the right for labels at line ends. `under` leaves a band between the plot and the x axis for
   tracks aligned with it, such as a trace's phases. */
export function plot(box, width, o) {
  const cats = o.cats;
  const left = o.left ?? (cats ? 14 + Math.max(...cats.map(labelWidth)) : o.yLabel ? 66 : 46);
  const m = { top: o.top ?? 14, right: o.right ?? 18, bottom: (o.xLabel ? 52 : 32) + (o.under || 0), left };
  const height = o.height ?? (cats
    ? m.top + m.bottom + cats.length * (o.rowHeight ?? 38)
    : Math.round(Math.max(260, Math.min(420, width * 0.5))) + (o.under || 0));
  box.replaceChildren();
  const svg = el("svg", { viewBox: `0 0 ${width} ${height}`, width, height, class: "plot", role: "img", "aria-label": o.label });
  box.append(svg);
  const p = { svg, width, height, x0: m.left, x1: width - m.right, y1: m.top, y0: height - m.bottom };
  p.axisY = p.y0 + (o.under || 0);
  p.x = scale(o.x[0], o.x[1], p.x0, p.x1);
  const grid = el("g", { class: "grid" }), axes = el("g", { class: "axis" });

  if (cats) {
    const band = (p.y0 - p.y1) / cats.length;
    p.row = (i) => p.y1 + band * (i + 0.5);
    cats.forEach((c, i) => {
      grid.append(el("line", { x1: p.x0, x2: p.x1, y1: p.row(i), y2: p.row(i) }));
      axes.append(text(p.x0 - 12, p.row(i) + 4, c, { "text-anchor": "end", class: "cat" }));
    });
  } else {
    p.y = scale(o.y[0], o.y[1], p.y0, p.y1);
    for (const t of o.yTicks ?? niceTicks(o.y[0], o.y[1], 5)) {
      if (o.grid !== false) grid.append(el("line", { x1: p.x0, x2: p.x1, y1: p.y(t), y2: p.y(t) }));
      axes.append(el("line", { x1: p.x0 - 5, x2: p.x0, y1: p.y(t), y2: p.y(t) }));
      axes.append(text(p.x0 - 9, p.y(t) + 4, (o.yFmt ?? pct)(t), { "text-anchor": "end" }));
    }
    axes.append(el("line", { class: "spine", x1: p.x0, x2: p.x0, y1: p.y0 + 0.5, y2: p.y1 }));
    if (o.yLabel) {
      const cy = (p.y0 + p.y1) / 2;
      axes.append(text(15, cy, o.yLabel, { class: "title", "text-anchor": "middle", transform: `rotate(-90 15 ${cy})` }));
    }
  }

  const xTicks = o.xTicks ?? niceTicks(o.x[0], o.x[1], Math.max(3, Math.min(8, Math.floor((p.x1 - p.x0) / 90))));
  // Label every other tick when labels would crowd.
  const every = xTicks.length > 1 && p.x(xTicks[1]) - p.x(xTicks[0]) < 46 ? 2 : 1;
  axes.append(el("line", { class: "spine", x1: p.x0, x2: p.x1, y1: p.axisY, y2: p.axisY }));
  xTicks.forEach((t, i) => {
    axes.append(el("line", { x1: p.x(t), x2: p.x(t), y1: p.axisY, y2: p.axisY + 5 }));
    if (i % every === 0) axes.append(text(p.x(t), p.axisY + 19, (o.xFmt ?? pct)(t), { "text-anchor": "middle" }));
  });
  if (o.xLabel) axes.append(text((p.x0 + p.x1) / 2, p.axisY + 43, o.xLabel, { class: "title", "text-anchor": "middle" }));
  svg.append(grid, axes);
  return p;
}

// A key under a chart, for when labels cannot sit on the marks themselves.
export function key(entries) {
  const div = document.createElement("div");
  div.className = "key";
  div.innerHTML = entries.map(({ label, color, dash, shape = "line" }) =>
    `<span><i class="sw ${shape}${dash ? " dash" : ""}" style="--c:${color}"></i>${label}</span>`).join("");
  return div;
}

/* Lines; each series is {xs, ys, color, label, dash, dots}. Labels sit at the line ends, pushed apart
   so they never overlap; on narrow charts they move to a key. `rules` are labelled horizontal lines. */
export function lineChart(box, o, series) {
  mount(box, (width) => {
    const labelled = series.filter((s) => s.label);
    const rules = o.rules || [];
    const direct = width >= 600 && labelled.length > 0;
    const right = direct ? 22 + Math.max(...[...labelled, ...rules].map((s) => labelWidth(s.label))) : 18;
    const p = plot(box, width, { ...o, right });
    const clampY = (v) => Math.max(o.y[0], Math.min(o.y[1], v));
    // Reference lines are labelled with the series when labels sit at the line ends, else just above their right end.
    const ends = [];
    for (const r of rules) {
      p.svg.append(el("line", { class: "rule", x1: p.x0, x2: p.x1, y1: p.y(r.y), y2: p.y(r.y), stroke: r.color, "stroke-dasharray": r.dash ?? "2 3" }));
      if (direct) ends.push({ s: { label: r.label, color: "var(--ink-3)" }, y: p.y(r.y), rule: true });
      else p.svg.append(text(p.x1 - 4, p.y(r.y) - 6, r.label, { class: "note", "text-anchor": "end" }));
    }
    for (const s of series) {
      const pts = s.xs.map((x, i) => [p.x(x), Number.isFinite(s.ys[i]) ? p.y(clampY(s.ys[i])) : null]);
      p.svg.append(el("path", { class: "line", d: path(pts), stroke: s.color, "stroke-dasharray": s.dash, "stroke-width": s.width }));
      if (s.dots) for (const [x, y] of pts) if (y !== null) p.svg.append(el("circle", { cx: x, cy: y, r: 3, fill: s.color }));
      const last = pts.findLast(([, y]) => y !== null);
      if (s.label && last) ends.push({ s, x: last[0], y: last[1] });
    }
    if (direct) {
      ends.sort((a, b) => a.y - b.y);
      for (let i = 1; i < ends.length; i++) ends[i].y = Math.max(ends[i].y, ends[i - 1].y + 15);
      const overflow = ends.length ? ends.at(-1).y - p.y0 : 0;
      if (overflow > 0) ends.forEach((e) => (e.y -= overflow));
      for (const e of ends) p.svg.append(text(p.x1 + 8, e.y + 4, e.s.label, { class: e.rule ? "note" : "end-label", fill: e.s.color }));
    } else if (labelled.length) {
      box.append(key(labelled.map((s) => ({ label: escapeHtml(s.label), color: s.color, dash: s.dash }))));
    }
  });
}

/* Named rows with marks along x: {label, span: [a, b], points: [{x, color, hollow, label}]}.
   A row's span is drawn as a bar (a confidence interval, or the range its points cover). */
export function dotChart(box, o, rows) {
  mount(box, (width) => {
    const p = plot(box, width, { ...o, cats: rows.map((r) => r.label) });
    for (const r of o.rules || []) {
      p.svg.append(el("line", { class: "rule", x1: p.x(r.x), x2: p.x(r.x), y1: p.y1 - 6, y2: p.y0, stroke: r.color ?? "var(--ink-3)", "stroke-dasharray": r.dash }));
    }
    rows.forEach((row, i) => {
      const y = p.row(i);
      if (row.span) p.svg.append(el("line", { class: "span", x1: p.x(row.span[0]), x2: p.x(row.span[1]), y1: y, y2: y }));
      for (const pt of row.points) {
        p.svg.append(el("circle", { cx: p.x(pt.x), cy: y, r: pt.r ?? 5.5, fill: pt.hollow ? "var(--paper)" : pt.color, stroke: pt.color, "stroke-width": 2 }));
        if (pt.label) p.svg.append(text(p.x(pt.x), y - 11, pt.label, { class: "note", "text-anchor": "middle" }));
      }
    });
  });
}

// A tiny chart for tables: one line per trace, the share of futures reaching that trace's answer.
export function sparkline(lines, width = 104, height = 26) {
  const x = scale(0, 1, 1, width - 1), y = scale(0, 1, height - 2, 2);
  const svg = el("svg", { viewBox: `0 0 ${width} ${height}`, width, height, class: "spark", "aria-hidden": "true" });
  svg.append(el("line", { x1: 0, x2: width, y1: y(0.8), y2: y(0.8), class: "spark-rule" }));
  for (const { fracs, values, color } of lines) {
    svg.append(el("path", { d: path(fracs.map((f, i) => [x(f), y(values[i])])), fill: "none", stroke: color, "stroke-width": 1.4, "stroke-opacity": 0.85 }));
  }
  return svg;
}

let hatches = 0;

/* The futures river of one trace: the share of resampled continuations reaching each answer, stacked over
   the reasoning, with the clocks as labelled rules, forced answers as rings, the hidden-state forecast as a
   dashed line, and under it the trace's phases and token entropy on the same token axis. */
export function river(box, trace, o) {
  const { color, order, cut, onCut, onHover } = o;
  mount(box, (width) => {
    const end = trace.span_end || 1;
    const p = plot(box, width, {
      x: [0, end], y: [0, 1], xFmt: tokens, xLabel: "Reasoning tokens", yLabel: "Futures", grid: false,
      top: 46, under: 64, height: Math.round(Math.max(300, Math.min(400, width * 0.38))) + 64,
      label: "Share of resampled futures reaching each answer across the reasoning",
    });
    const { x, y, svg } = p;
    const cuts = trace.cuts;

    // Shares count only futures that finished; hatching shows through where none did.
    const hatch = `hatch-${++hatches}`;
    svg.append(el("defs", {}, [el("pattern", { id: hatch, width: 6, height: 6, patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)" },
      [el("line", { x1: 0, y1: 0, x2: 0, y2: 6, class: "hatch" })])]));
    svg.append(el("rect", { x: p.x0, y: p.y1, width: p.x1 - p.x0, height: p.y0 - p.y1, fill: `url(#${hatch})` }));

    // Bands, bottom-up in answer order, straight between cuts.
    const base = cuts.map(() => 0);
    for (const c of order) {
      const lower = base.slice();
      const upper = cuts.map((k, i) => (base[i] += k.dist[c] || 0));
      if (upper.every((u, i) => u - lower[i] < 1e-6)) continue;
      const top = cuts.map((k, i) => [x(k.pos), y(upper[i])]);
      const bottom = cuts.map((k, i) => [x(k.pos), y(lower[i])]).reverse();
      svg.append(el("path", { class: "band", d: `${path(top)}${path(bottom).replace(/^M/, "L")}Z`, fill: color(c) }));
    }
    // Rug of cut positions along the top edge.
    for (const k of cuts) svg.append(el("line", { class: "rug", x1: x(k.pos), x2: x(k.pos), y1: p.y1 - 4, y2: p.y1 }));

    if (cuts[0].latent_p_final !== undefined) {
      svg.append(el("path", { class: "line forecast", d: path(cuts.map((k) => [x(k.pos), y(k.latent_p_final)])) }));
    }
    for (const k of cuts) svg.append(el("circle", { class: "forced-ring", cx: x(k.pos), cy: y(k.forced_dist[trace.final] ?? 0), r: 3.4 }));
    for (const fork of trace.forks.filter((f) => f.significant)) {
      const mid = (x(cuts[fork.from].pos) + x(cuts[fork.from + 1].pos)) / 2;
      svg.append(el("path", { class: "fork", d: `M${mid - 5},${p.y1 + 1} L${mid + 5},${p.y1 + 1} L${mid},${p.y1 + 9}Z` }));
    }

    // Clocks: rules from the axis to a label row above the plot; rows stagger so labels never collide.
    const placed = [];
    for (const [k, name, stroke] of CLOCKS) {
      const clock = trace.clocks[k];
      if (!clock) continue;
      const cx = x(clock.pos), w = labelWidth(name) + 8;
      const right = cx + w > p.x1 + 14;
      const span = right ? [cx - w, cx] : [cx, cx + w];
      let row = 0;
      while (placed.some((q) => q.row === row && q.span[0] < span[1] && span[0] < q.span[1])) row++;
      placed.push({ row, span });
      const ly = p.y1 - 10 - row * 15;
      svg.append(el("line", { class: "clock", x1: cx, x2: cx, y1: p.y0, y2: ly + 3, stroke }));
      svg.append(text(right ? cx - 4 : cx + 4, ly, name, { class: "clock-label", fill: stroke, "text-anchor": right ? "end" : "start" }));
    }

    // Tracks under the plot: phases, then token entropy.
    const track = (top, h, label) => {
      svg.append(text(p.x0 - 9, top + h / 2 + 4, label, { class: "note", "text-anchor": "end" }));
      return [top, h];
    };
    if (trace.phases) {
      const [top, h] = track(p.y0 + 10, 12, "Phase");
      const fill = Object.fromEntries(PHASES.map(([k, , c]) => [k, c]));
      cuts.forEach((k, i) => {
        const stop = i + 1 < cuts.length ? cuts[i + 1].pos : end;
        if (stop > k.pos) svg.append(el("rect", { x: x(k.pos), y: top, width: Math.max(x(stop) - x(k.pos) - 1, 0.5), height: h, fill: fill[trace.phases[i]] }));
      });
    }
    const ent = (trace.token_entropy || []).filter(([i]) => i <= end);
    if (ent.length) {
      const [top, h] = track(p.y0 + 28, 28, "Entropy");
      const ey = scale(0, Math.max(1, ...ent.map(([, v]) => v)), top + h, top);
      svg.append(el("path", { class: "entropy", d: ent.map(([i, v]) => `M${x(i).toFixed(1)},${top + h}V${ey(v).toFixed(1)}`).join("") }));
    }

    if (cut !== null && cut !== undefined && cuts[cut]) {
      const ax = x(cuts[cut].pos);
      svg.append(el("line", { class: "active", x1: ax, x2: ax, y1: p.axisY, y2: p.y1 }));
      svg.append(el("path", { class: "active-head", d: `M${ax - 6},${p.axisY + 9} L${ax + 6},${p.axisY + 9} L${ax},${p.axisY + 1}Z` }));
    }

    // Hit areas: each cut owns the span to halfway towards its neighbours.
    cuts.forEach((k, i) => {
      const a = i ? (x(cuts[i - 1].pos) + x(k.pos)) / 2 : p.x0;
      const b = i < cuts.length - 1 ? (x(k.pos) + x(cuts[i + 1].pos)) / 2 : p.x1;
      const hit = el("rect", { class: "hit", x: a, y: p.y1, width: Math.max(b - a, 1), height: p.axisY - p.y1 });
      hit.addEventListener("click", () => onCut?.(i));
      hit.addEventListener("mousemove", (e) => onHover?.(e, i));
      hit.addEventListener("mouseleave", () => onHover?.(null));
      svg.append(hit);
    });
  });
}
