// Lines and words over the weights, each faded in by how large its subject is on screen: module outlines and
// names, then head and neuron boundaries, then the grid of single weights, then their values. Outlines and names
// are projected through the camera, so they follow the plates into the tower; the finer marks are for the map.

import type { Activity } from "./activity";
import { type Layout, type Piece, type Placed, pieceSize } from "./layout";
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
  selected: { rect: Rect; g: number } | null = null; // what a search or click found
  marks: { rect: Rect; g: number }[] = []; // skipped layers, edited neurons and heads
  activity: Activity | null = null; // lights neurons and heads by how hard they fired on the latest prompt
  veil: { rect: Rect; g: number }[] = []; // a stepped pass: the parts not yet run, darkened
  current: { rect: Rect; g: number } | null = null; // and the part running now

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
    for (const v of this.veil) {
      const q = corners(space, v.rect, v.g);
      if (q) { polygon(c, q); c.fill(); }
    }
    this.frames(space);
    if (this.current) {
      const q = corners(space, this.current.rect, this.current.g);
      if (q) { c.strokeStyle = "rgb(200,255,90)"; c.lineWidth = 2; polygon(c, q); c.stroke(); }
    }
    c.setLineDash([4, 3]);
    c.strokeStyle = "rgba(255,143,61,0.95)";
    c.lineWidth = 1.5;
    for (const m of this.marks) {
      const q = corners(space, m.rect, m.g);
      if (q) { polygon(c, q); c.stroke(); }
    }
    c.setLineDash([]);
    if (this.selected) {
      const q = corners(space, this.selected.rect, this.selected.g);
      if (q) {
        c.strokeStyle = "rgba(255,255,255,0.9)";
        c.lineWidth = 1.5;
        polygon(c, q);
        c.stroke();
      }
    }
    if (space.mode !== "2d") return;
    for (const p of this.layout.placed) {
      p.pieces.forEach((piece) => {
        const [w, h] = pieceSize(p, piece);
        const [sx, sy] = view.screenOf(piece.x, piece.y);
        if (sx > view.width || sy > view.height || sx + w * view.s < 0 || sy + h * view.s < 0) return;
        if (p.groups && this.activity) this.glow(p, piece, view, this.activity);
        this.cells(p, piece, view);
        if (p.groups) this.groups(p, piece, view);
      });
    }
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

  /** Light each neuron's line or head's band by how hard it fired; where a pixel spans several, the strongest. */
  private glow(p: Placed, piece: Piece, view: View, activity: Activity): void {
    const level = activity.level(p);
    if (!level) return;
    const g = p.groups!, alongX = (g.axis === 0) === p.transpose;
    const spacing = g.size * (g.axis === 0 ? p.rowScale : p.colScale) * view.s;
    const [w, h] = pieceSize(p, piece);
    const [sx, sy] = view.screenOf(piece.x, piece.y);
    const start = alongX ? sx : sy, across0 = Math.max(alongX ? sy : sx, 0);
    const across1 = Math.min(alongX ? sy + h * view.s : sx + w * view.s, alongX ? view.height : view.width);
    const end = Math.min(start + g.count * spacing, alongX ? view.width : view.height);
    const step = Math.max(1, spacing); // one stripe per group, or per pixel when groups are finer
    const c = this.ctx;
    for (let at = Math.max(start, start + Math.floor((0 - start) / step) * step); at < end; at += step) {
      const i0 = Math.floor((at - start) / spacing), i1 = Math.min(g.count, Math.max(i0 + 1, Math.floor((at + step - start) / spacing)));
      let k = 0;
      for (let i = i0; i < i1; i++) k = Math.max(k, level(i));
      if (k < 0.05) continue;
      c.fillStyle = `rgba(200,255,90,${(0.15 + 0.65 * k).toFixed(3)})`;
      if (alongX) c.fillRect(at, across0, step, across1 - across0);
      else c.fillRect(across0, at, across1 - across0, step);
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

function polygon(c: CanvasRenderingContext2D, q: [number, number][]): void {
  c.beginPath();
  q.forEach(([x, y], i) => (i ? c.lineTo(x, y) : c.moveTo(x, y)));
  c.closePath();
}
