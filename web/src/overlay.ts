// Lines and words over the weights, each faded in by how large its subject is on screen: module outlines and
// names, then head and neuron boundaries, then the grid of single weights, then their values. Outlines and names
// are projected through the camera, so they follow the plates into the tower; the finer marks are for the map.
// During a stepped pass it also draws the route through the layers and how much each part wrote to the stream.

import { type Activity, type Step, heatCss } from "./activity";
import { type Layout, type Piece, type Placed, pieceSize, regionRect } from "./layout";
import { type Hop, layerOf, layerParts } from "./targets";
import type { Tiles } from "./tiles";
import type { Space } from "./space";
import type { Rect, View } from "./view";

const smooth = (a: number, b: number, x: number) => {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};

/** Where cell (row, col) of a piece sits on the map: top-left corner and size. */
export function cellRect(p: Placed, piece: Piece, row: number, col: number): [number, number, number, number] {
  const along = (row - piece.r0) * p.rowScale, across = col * p.colScale;
  return p.transpose ? [piece.x + along, piece.y + across, p.rowScale, p.colScale] : [piece.x + across, piece.y + along, p.colScale, p.rowScale];
}

export function formatValue(v: number): string {
  if (!Number.isFinite(v)) return "–";
  const a = Math.abs(v);
  const text = a !== 0 && (a < 1e-3 || a >= 1e4) ? v.toExponential(1) : a < 1 ? v.toFixed(4).replace(/^(-?)0\./, "$1.") : v.toPrecision(4);
  return text.replace("-", "−");
}

export class Overlay {
  private ctx: CanvasRenderingContext2D;
  private dpr = 1;
  selected: { rect: Rect; g: number } | null = null; // a unit picked in the word lookup
  hover: { rect: Rect; g: number } | null = null; // what the pointer points at
  target: { rect: Rect; g: number } | null = null; // what the editor acts on
  marks: { rect: Rect; g: number }[] = []; // skipped layers, edited neurons and heads
  veil: { rect: Rect; g: number }[] = []; // a stepped pass: the parts not yet run, darkened
  current: { rect: Rect; g: number } | null = null; // and the part running now
  route: { order: number[]; step: Step; activity: Activity } | null = null; // the pass's way through the layers
  rows: { tensor: string; row: number; text: string; t: number }[] = []; // embedding or unembedding rows in play
  pulse: Pulse | null = null; // the pass travelling on the latest step
  private ending: Pulse[] = []; // earlier steps' pulses, hurrying to their end
  quiet = false; // the pass's marks hidden while something else (a word looked up) lights the map

  /** True while something here moves, so the page keeps drawing. */
  get animating(): boolean { return [this.pulse, ...this.ending].some((p) => p && !over(p)); }

  /** Send a step's pulse; one still running runs on to its end in a fifth of a second, its traces fading as usual. */
  launch(p: Pulse | null): void {
    const old = this.pulse, now = performance.now();
    if (old && p) {
      const front = (now - old.start) / old.per, left = old.hops.length - front;
      if (left > 0) { old.per = 200 / Math.max(left, 1e-3) > old.per ? old.per : 200 / left; old.start = now - front * old.per; }
      this.ending.push(old);
    }
    if (!p) this.ending = [];
    if (this.ending.length > 2) this.ending.splice(0, this.ending.length - 2); // at speed, only the latest few still show
    // A fast pulse keeps only its strongest lines, the fewer the shorter its hops: at that pace the eye takes in the
    // sweep, not each spark, and the strongest carry its look.
    if (p && p.per < FAST) {
      const keep = Math.max(12, Math.round(p.per / 2));
      p.hops = p.hops.map((h) => (h.lines.length <= keep ? h : { ...h, lines: [...h.lines].sort((x, y) => y.w - x.w).slice(0, keep) }));
    }
    this.pulse = p;
  }

  constructor(private canvas: HTMLCanvasElement, private layout: Layout, private tiles: Tiles) {
    this.ctx = canvas.getContext("2d")!;
  }

  resize(w: number, h: number): void {
    this.dpr = Math.min(devicePixelRatio, 2);
    this.canvas.width = Math.round(w * this.dpr);
    this.canvas.height = Math.round(h * this.dpr);
  }

  draw(space: Space): void {
    const c = this.ctx, view = space.view;
    c.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    c.clearRect(0, 0, space.width, space.height);
    c.textBaseline = "top";
    c.fillStyle = "rgba(16,18,22,0.72)";
    for (const v of this.quiet ? [] : this.veil) for (const q of this.shapes(space, v)) { polygon(c, q); c.fill(); }
    this.frames(space);
    if (this.route && !this.quiet) this.drawRoute(space, this.route);
    if (!this.quiet) {
      this.drawRows(space);
      this.ending = this.ending.filter((p) => !over(p));
      for (const p of [...this.ending, this.pulse]) if (p) this.drawPulse(space, p);
    }
    // Outlines: the part running now, what the word lookup picked, what the editor acts on, what the pointer is on.
    const outline = (r: { rect: Rect; g: number } | null, width: number, glow: number) => {
      if (!r) return;
      c.strokeStyle = "rgba(255,255,255,0.95)"; c.lineWidth = width;
      c.shadowColor = "rgba(255,255,255,0.55)"; c.shadowBlur = glow;
      for (const q of this.shapes(space, r)) { polygon(c, q); c.stroke(); }
      c.shadowBlur = 0;
    };
    if (!this.quiet) outline(this.current, 2, 12);
    c.setLineDash([4, 3]);
    c.strokeStyle = "rgba(255,143,61,0.95)";
    c.lineWidth = 1.5;
    for (const m of this.marks) for (const q of this.shapes(space, m)) { polygon(c, q); c.stroke(); }
    c.setLineDash([]);
    outline(this.selected, 1.5, 0);
    outline(this.target, 2, 10);
    outline(this.hover, 1.5, 6);
    if (space.mode !== "2d") return;
    for (const p of this.layout.placed) {
      p.pieces.forEach((piece) => {
        const [w, h] = pieceSize(p, piece);
        const [sx, sy] = view.screenOf(piece.x, piece.y);
        if (sx > view.width || sy > view.height || sx + w * view.s < 0 || sy + h * view.s < 0) return;
        this.cells(p, piece, view);
        if (p.groups) this.groups(p, piece, view);
      });
    }
  }

  /** A part's outline on screen. In the tower a layer, its attention or its MLP spans several cards, each centred
   *  on its own, so the part is drawn as the outlines of its cards; on the flat map, and for one matrix, as itself. */
  shapes(space: Space, r: { rect: Rect; g: number }): [number, number][][] {
    const node = (r.rect as { node?: { path: string } }).node;
    let parts = [r];
    if (space.t > 0 && node) {
      const cards = new Set(this.layout.placed.filter((p) => p.node.path.startsWith(`${node.path}.`) && p.group >= 0).map((p) => p.group));
      if (cards.size > 1) parts = [...cards].map((g) => ({ rect: this.layout.groups[g], g }));
    }
    return parts.map((x) => corners(space, x.rect, x.g)).filter((q): q is [number, number][] => q !== null);
  }

  private label(text: string, x: number, y: number, alpha: number, size = 12, weight = 500): void {
    if (alpha <= 0.01) return;
    const c = this.ctx;
    c.font = `${weight} ${size}px -apple-system, "SF Pro Text", "Helvetica Neue", sans-serif`;
    c.globalAlpha = alpha;
    c.lineWidth = 3;
    c.strokeStyle = "rgba(16,18,22,0.85)";
    c.strokeText(text, x, y);
    c.fillStyle = "#e9edf2";
    c.fillText(text, x, y);
    c.globalAlpha = 1;
  }

  private frames(space: Space): void {
    const c = this.ctx;
    for (const f of this.layout.frames) {
      if (f.kind === "stack") continue;
      const q = corners(space, f, f.group);
      if (!q) continue;
      const xs = q.map((p) => p[0]), ys = q.map((p) => p[1]);
      if (Math.min(...xs) > space.width || Math.min(...ys) > space.height || Math.max(...xs) < 0 || Math.max(...ys) < 0) continue;
      const [sx, sy] = q[0];
      const sw = Math.hypot(q[1][0] - sx, q[1][1] - sy), sh = Math.hypot(q[3][0] - sx, q[3][1] - sy);
      const matrix = ["linear", "embedding", "lm_head", "norm"].includes(f.kind);
      const big = Math.max(sw, sh);
      const outline = matrix ? 0.16 * smooth(24, 90, big) : 0.1 * smooth(16, 60, sw) * (1 - space.t);
      if (outline > 0.01) {
        c.strokeStyle = `rgba(233,237,242,${outline})`;
        c.lineWidth = 1;
        polygon(c, q);
        c.stroke();
      }
      // Names only where their corner is on screen; the breadcrumb names what is around you.
      if (sx < -4 || sy < -4) continue;
      if (f.kind === "block") {
        const size = Math.max(11, Math.min(26, sw * 0.07));
        this.label(f.label, sx + 6, sy + 5, smooth(34, 80, sw) * (1 - 0.6 * smooth(900, 2400, sw)), size, 600);
      } else if (f.kind === "attention" || f.kind === "mlp") {
        this.label(f.label, sx + 6, sy + 5, smooth(150, 280, sw));
      } else if (matrix && f.kind !== "norm") { // norm strips are too thin to label; the hover card names them
        this.label(f.label, sx + 6, sy + 5, smooth(150, 200, big), f.kind === "linear" ? 12 : 13, 600);
      }
    }
  }

  /** Boundaries between heads or neurons, and their numbers once there is room. */
  private groups(p: Placed, piece: Piece, view: View): void {
    const g = p.groups!;
    const alongX = (g.axis === 0) === p.transpose;
    const spacing = g.size * (g.axis === 0 ? p.rowScale : p.colScale) * view.s;
    if (spacing < 5) return;
    const [w, h] = pieceSize(p, piece);
    const [sx, sy] = view.screenOf(piece.x, piece.y);
    const sw = w * view.s, sh = h * view.s;
    const first = Math.max(0, Math.floor(((alongX ? -sx : -sy)) / spacing));
    const last = Math.min(g.count, Math.ceil(((alongX ? view.width - sx : view.height - sy)) / spacing));
    const c = this.ctx;
    c.strokeStyle = `rgba(16,18,22,${0.75 * smooth(5, 18, spacing)})`;
    c.lineWidth = spacing > 40 ? 2 : 1;
    c.beginPath();
    for (let i = Math.max(1, first); i <= last && i < g.count; i++) {
      const at = Math.round((alongX ? sx : sy) + i * spacing) + 0.5;
      if (alongX) { c.moveTo(at, Math.max(sy, 0)); c.lineTo(at, Math.min(sy + sh, view.height)); }
      else { c.moveTo(Math.max(sx, 0), at); c.lineTo(Math.min(sx + sw, view.width), at); }
    }
    c.stroke();
    const alpha = smooth(26, 44, spacing);
    if (alpha <= 0.01) return;
    for (let i = first; i < last; i++) {
      const mid = (alongX ? sx : sy) + (i + 0.5) * spacing;
      const text = String(i);
      if (alongX) this.label(text, mid - 3 * text.length, Math.max(sy, 0) + 6, alpha, 11, 500);
      else this.label(text, Math.max(sx, 0) + 6, mid - 6, alpha, 11, 500);
    }
  }

  /** Inside the layer running now, on the flat map: arrows from the stream to attention, attention to the stream,
   *  and so on, labelled with how much each part wrote. */
  private drawRoute(space: Space, { order, step, activity }: { order: number[]; step: Step; activity: Activity }): void {
    const c = this.ctx, blocks = new Map<number, { rect: Rect; g: number }>();
    for (const f of this.layout.frames) if (f.kind === "block" && /\.\d+$/.test(f.node.path)) blocks.set(layerOf(f.node.path), { rect: f, g: f.group });
    if (step.index < 0 || step.index >= order.length || space.t > 0) return; // in the tower a layer's parts are separate cards
    // Inside the current layer: stream -> attention -> stream -> MLP -> stream.
    const layer = order[step.index], parts = layerParts(this.layout, layer), w = activity.writes(layer);
    const hops: [Rect | undefined, Rect | undefined, number, string][] = [
      [parts.inNorm, parts.attention, 0, ""], [parts.attention, parts.midNorm, 1, w ? `+${Math.round(100 * w.attention)}%` : ""],
      [parts.midNorm, parts.mlp, 2, ""], [parts.mlp, parts.block && { ...parts.block, x: parts.block.x + parts.block.w, w: 0 }, 3, w && w.mlp ? `+${Math.round(100 * w.mlp)}%` : ""],
    ];
    const g = blocks.get(layer)?.g ?? -1, b0 = parts.block && corners(space, parts.block, g);
    if (!b0 || Math.hypot(b0[1][0] - b0[0][0], b0[1][1] - b0[0][1]) < 280) return; // only once the layer is large
    for (const [from, to, sub, label] of hops) {
      if (!from || !to) continue;
      // Level, at the middle of the height the two share.
      const y = (Math.max(from.y, to.y) + Math.min(from.y + from.h, to.y + to.h)) / 2;
      const a = space.project(from.x + from.w, y, g), b = space.project(to.x, y, g);
      if (!a || !b) continue;
      const live = sub <= step.sub;
      if (Math.hypot(b[0] - a[0], b[1] - a[1]) < 6 && !label) continue;
      c.strokeStyle = c.fillStyle = live ? "rgba(255,255,255,0.9)" : "rgba(233,237,242,0.25)";
      c.lineWidth = live ? 2 : 1;
      arrow(c, a, b);
      if (label && live) this.label(`${label} of the stream`, (a[0] + b[0]) / 2 - 30, Math.min(a[1], b[1]) - 22, 1, 12, 600);
    }
  }

  /** The step's computation, travelling (see Targets.route): each hop one operation, all its heads or neurons at
   *  once. Every line is a spark on a slight bow from where the signal was to where it goes, as bright and thick
   *  as its unit fired relative to the strongest, leaving a faint trace; sparks set off a little apart, so many
   *  read as many, and each flares where it lands. Light adds up where lines share a path. */
  private drawPulse(space: Space, p: Pulse): void {
    if (!p.hops.length) return;
    const n = p.hops.length, front = (performance.now() - p.start) / p.per; // in hops
    const TAIL = tail(p.per), fade = Math.min(1, Math.max(0, n + TAIL - front)); // everything dims out after the last hop
    const c = this.ctx;
    c.lineCap = "round";
    c.globalCompositeOperation = "lighter";
    p.hops.forEach((hop, k) => {
      if (front <= k || front - (k + 1) > TAIL) return; // not reached, or long behind
      const behind = Math.max(0, front - (k + 1)) / TAIL, life = (1 - behind) * fade; // 1 while running, then fading
      hop.lines.forEach((line, j) => {
        const a = space.project(line.a.x, line.a.y, line.a.g), b = space.project(line.b.x, line.b.y, line.b.g);
        if (!a || !b) return;
        const w = Math.sqrt(line.w); // activations are heavy-tailed: a square root keeps the many weaker units in sight
        const r1 = hash(j * 2 + 1), r2 = hash(j * 2 + 2);
        const go = (front - k - 0.3 * r1) / 0.7; // 0..1 along the line; sparks leave up to 0.3 hop apart
        if (go <= 0) return;
        // A slight bow, alternating sides, so lines from one place fan out rather than lie on one another.
        const dx = b[0] - a[0], dy = b[1] - a[1], bow = (r2 - 0.5) * 0.25;
        const cx = (a[0] + b[0]) / 2 - dy * bow, cy = (a[1] + b[1]) / 2 + dx * bow;
        const at = (t: number): [number, number] => {
          const u = 1 - t;
          return [u * u * a[0] + 2 * u * t * cx + t * t * b[0], u * u * a[1] + 2 * u * t * cy + t * t * b[1]];
        };
        const head = Math.min(1, go);
        // The trace: the whole way so far, faint.
        c.strokeStyle = heatCss(0.25 + 0.5 * w, 0.12 * w * life);
        c.lineWidth = 0.6 + w;
        c.beginPath(); c.moveTo(a[0], a[1]); c.quadraticCurveTo(a[0] + (cx - a[0]) * head, a[1] + (cy - a[1]) * head, ...at(head)); c.stroke(); // the bow cut at the head
        // The spark: a short tail brightening to its head, while it travels.
        if (go < 1.25) {
          const tail = 0.3, steps = p.per < FAST ? 1 : 3; // too quick to see the tail's shading
          for (let s = 0; s < steps; s++) {
            const t0 = Math.max(0, head - tail * (1 - s / steps)), t1 = Math.max(0, head - tail * (1 - (s + 1) / steps));
            if (t1 <= t0) continue;
            const glow = ((s + 1) / steps) * Math.max(0, 1 - Math.max(0, go - 1) * 4) * life;
            const [x0, y0] = at(t0), [x1, y1] = at(t1);
            c.strokeStyle = heatCss(0.45 + 0.55 * w, (0.25 + 0.75 * w) * glow);
            c.lineWidth = 0.8 + 2.2 * w * ((s + 1) / steps);
            c.beginPath(); c.moveTo(x0, y0); c.lineTo(x1, y1); c.stroke();
          }
        }
        // The landing: a flare at the cell it reached, swelling and fading.
        if (go >= 1) {
          const age = (go - 1) * 0.7; // in hops since it landed
          const flare = Math.max(0, 1 - age / 0.8) * life;
          if (flare > 0) {
            const rad = 0.8 + (1.2 + 3 * w) * Math.min(1, age * 3);
            c.fillStyle = heatCss(0.85, 0.35 * w * flare);
            c.beginPath(); c.arc(b[0], b[1], rad, 0, 2 * Math.PI); c.fill();
          }
        }
      });
    });
    c.globalCompositeOperation = "source-over";
  }

  /** How far the pulse has carried the pass: the point of the last hop it has finished, or null once it is over
   *  (or before its first hop ends, when it is `undefined`). */
  reached(): Step | null | undefined {
    const p = this.pulse;
    if (!p) return null;
    const done = Math.floor((performance.now() - p.start) / p.per);
    return done >= p.hops.length ? null : done < 1 ? undefined : p.hops[done - 1].step;
  }

  /** Rows of the embedding or unembedding in play: the token being read, the candidates for the next. */
  private drawRows(space: Space): void {
    const c = this.ctx, labels: { text: string; x: number; y: number; at: number; w: number }[] = [];
    for (const r of this.rows) {
      const p = this.layout.placed.find((q) => q.tensor === r.tensor);
      const piece = p?.pieces.find((q) => r.row >= q.r0 && r.row < q.r1);
      if (!p || !piece) continue;
      const [x, y, w, h] = regionRect(p, piece, r.row, r.row + 1, 0, p.cols);
      const q = corners(space, { x, y, w, h }, p.group);
      if (!q) continue;
      c.strokeStyle = c.fillStyle = heatCss(r.t);
      c.lineWidth = 2;
      polygon(c, q); c.stroke();
      if (Math.hypot(q[1][0] - q[0][0], q[1][1] - q[0][1]) < 3) continue; // a row seen edge-on
      // Labelled outside the table, on its left, with a leader from the row.
      const [ex, ey] = q[0].map((v, i) => (v + q[3][i]) / 2);
      c.beginPath(); c.arc(ex, ey, 3, 0, 2 * Math.PI); c.fill();
      c.font = "600 12px -apple-system, sans-serif";
      const tw = c.measureText(r.text).width, outside = ex - 14 - tw >= 8; // inside the table when its left is off screen
      labels.push({ text: r.text, x: outside ? ex - 14 - tw : ex + 10, y: ey - 7, at: ey, w: outside ? tw : -10 });
    }
    // Push labels apart so neighbouring rows stay readable.
    labels.sort((a, b) => a.y - b.y).forEach((l, i) => { if (i) l.y = Math.max(l.y, labels[i - 1].y + 17); });
    for (const l of labels) {
      c.strokeStyle = "rgba(238,241,245,0.4)"; c.lineWidth = 1;
      c.beginPath(); c.moveTo(l.x + l.w + 3, l.y + 7); c.lineTo(l.x + l.w + 11, l.at); c.stroke();
      this.label(l.text, l.x, l.y, 1, 12, 600);
    }
  }

  /** The grid of single weights and, closer still, their values. */
  private cells(p: Placed, piece: Piece, view: View): void {
    const cw = (p.transpose ? p.rowScale : p.colScale) * view.s, ch = (p.transpose ? p.colScale : p.rowScale) * view.s;
    const small = Math.min(cw, ch);
    if (small < 12) return;
    const [w, h] = pieceSize(p, piece);
    const [sx, sy] = view.screenOf(piece.x, piece.y);
    const x0 = Math.max(0, Math.floor(-sx / cw)), x1 = Math.min(Math.round(w * view.s / cw), Math.ceil((view.width - sx) / cw));
    const y0 = Math.max(0, Math.floor(-sy / ch)), y1 = Math.min(Math.round(h * view.s / ch), Math.ceil((view.height - sy) / ch));
    const c = this.ctx;
    c.strokeStyle = `rgba(16,18,22,${0.6 * smooth(12, 28, small)})`;
    c.lineWidth = 1;
    c.beginPath();
    for (let i = x0; i <= x1; i++) { const x = Math.round(sx + i * cw) + 0.5; c.moveTo(x, sy + y0 * ch); c.lineTo(x, sy + y1 * ch); }
    for (let j = y0; j <= y1; j++) { const y = Math.round(sy + j * ch) + 0.5; c.moveTo(sx + x0 * cw, y); c.lineTo(sx + x1 * cw, y); }
    c.stroke();
    const alpha = smooth(30, 42, cw);
    if (alpha <= 0.01 || ch < 18) return;
    const size = Math.min(14, Math.max(9, cw / 4.2));
    for (let i = x0; i < x1; i++) {
      for (let j = y0; j < y1; j++) {
        const [row, col] = p.transpose ? [piece.r0 + i, j] : [piece.r0 + j, i];
        const v = this.tiles.value(p.tensor, row, col);
        if (v === undefined) continue;
        const text = formatValue(v);
        this.ctx.font = `500 ${size}px -apple-system, "SF Pro Text", sans-serif`;
        const tw = this.ctx.measureText(text).width;
        this.label(text, sx + (i + 0.5) * cw - tw / 2, sy + (j + 0.5) * ch - size / 2, alpha, size, 500);
      }
    }
  }
}

/** Screen corners of a map rectangle of a group (clockwise from top-left), or null if any is behind the camera. */
function corners(space: Space, r: Rect, g: number): [number, number][] | null {
  const q = [[r.x, r.y], [r.x + r.w, r.y], [r.x + r.w, r.y + r.h], [r.x, r.y + r.h]].map(([x, y]) => space.project(x, y, g));
  return q.every((p) => p !== null) ? (q as [number, number][]) : null;
}

/** Milliseconds per hop: every operation takes the same time, and a long journey no more than a second and a half. */
export const hopTime = (n: number) => Math.min(240, 1500 / n);
/** How many hops the traces last behind the front: a hop and a half, and at least a quarter second. */
const tail = (per: number) => Math.max(1.5, 250 / per);

const FAST = 120; // ms per hop below which a pulse is drawn lighter

/** The computation of a step, travelling: its hops, when it set off, and milliseconds per hop. */
export interface Pulse { hops: Hop[]; start: number; per: number }
const over = (p: Pulse) => performance.now() - p.start > p.per * (p.hops.length + tail(p.per)) + 50;

/** A fixed pseudo-random number in [0, 1) for an index: each line keeps its own stagger and bow from frame to frame. */
function hash(i: number): number {
  const x = Math.sin(i * 12.9898) * 43758.5453;
  return x - Math.floor(x);
}

function arrow(c: CanvasRenderingContext2D, a: [number, number], b: [number, number]): void {
  const ang = Math.atan2(b[1] - a[1], b[0] - a[0]);
  c.beginPath(); c.moveTo(a[0], a[1]); c.lineTo(b[0] - 6 * Math.cos(ang), b[1] - 6 * Math.sin(ang)); c.stroke();
  c.beginPath(); c.moveTo(b[0], b[1]);
  c.lineTo(b[0] - 9 * Math.cos(ang - 0.45), b[1] - 9 * Math.sin(ang - 0.45));
  c.lineTo(b[0] - 9 * Math.cos(ang + 0.45), b[1] - 9 * Math.sin(ang + 0.45));
  c.closePath(); c.fill();
}

function polygon(c: CanvasRenderingContext2D, q: [number, number][]): void {
  c.beginPath();
  q.forEach(([x, y], i) => (i ? c.lineTo(x, y) : c.moveTo(x, y)));
  c.closePath();
}
