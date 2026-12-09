// Where each edit lies on the map, so it can be marked: the layers left out, the neurons or heads it scales.

import type { Activity, Step } from "./activity";
import type { Edit } from "./api";
import { FIRST_NORMS, type Layout, type Placed, pieceSize, regionRect } from "./layout";
import { cellRect } from "./overlay";
import type { Rect } from "./view";

export const layerOf = (path: string) => {
  const m = path.match(/\.(\d+)(?=\.|$)/); // the first number in a path is the layer: model.layers.3, transformer.h.3
  return m ? Number(m[1]) : -1;
};

/** Group `index` of a tensor (a head's rows, a neuron's line) as a map rectangle; tall tables use their first piece. */
export function groupRect(p: Placed, index: number): Rect {
  const g = p.groups!, piece = p.pieces[0];
  const [x, y] = cellRect(p, piece, g.axis === 0 ? index * g.size : 0, g.axis === 1 ? index * g.size : 0);
  const [w, h] = pieceSize(p, piece);
  const alongX = (g.axis === 0) === p.transpose;
  const span = g.size * (g.axis === 0 ? p.rowScale : p.colScale);
  return alongX ? { x, y: piece.y, w: span, h } : { x: piece.x, y, w, h: span };
}

/** A point on the map, on plate `g` (the layer's plate in the tower). */
export interface At { x: number; y: number; g: number }
/** One operation of a pass, as lines from where the signal was to where it goes, and the point of the pass it
 *  reaches; a line's `w` (0..1) is how strongly its unit fired, relative to the strongest, times the share of
 *  that unit's signal the line carries. */
export interface Hop { lines: { a: At; b: At; w: number }[]; step: Step }

/** A layer's parts: its frame, attention and MLP frames, and the norms that read the stream before each. */
interface Parts { block?: Rect; attention?: Rect; mlp?: Rect; inNorm?: Rect; midNorm?: Rect; norms: { in?: Placed; mid?: Placed } }
export function layerParts(layout: Layout, layer: number): Parts {
  const out: Parts = { norms: {} };
  for (const f of layout.frames) {
    if (layerOf(f.node.path) !== layer) continue;
    if (f.kind === "block" && /\.\d+$/.test(f.node.path)) out.block = f;
    else if ((f.kind === "attention" || f.kind === "mlp") && /\.\d+\.[^.]+$/.test(f.node.path)) out[f.kind] = f;
  }
  for (const p of layout.placed) {
    if (p.node.kind !== "norm" || layerOf(p.node.path) !== layer || /q_norm|k_norm/.test(p.node.path)) continue;
    const [x, y, w, h] = regionRect(p, p.pieces[0], 0, p.rows, 0, p.cols), r = { x, y, w, h };
    if (FIRST_NORMS.has(p.node.path.slice(p.node.path.lastIndexOf(".") + 1))) { out.inNorm = r; out.norms.in = p; } else if (!out.midNorm) { out.midNorm = r; out.norms.mid = p; }
  }
  return out;
}

const centre = (r: Rect, g: number): At => ({ x: r.x + r.w / 2, y: r.y + r.h / 2, g });
/** A matrix's rectangle on the map (its first piece; only embeddings wrap into more). */
const matrixRect = (p: Placed): Rect => { const [w, h] = pieceSize(p, p.pieces[0]); return { x: p.pieces[0].x, y: p.pieces[0].y, w, h }; };
const HEADS = 64, NEURONS = 256; // the most units a hop fans out to (every head, in practice)
const KEEP = 0.03; // and only those at least this share of the strongest
const LINKS = 8; // the stream entries drawn per unit: those it read or wrote most

export class Targets {
  constructor(private layout: Layout) {}

  /** For a stepped pass: the parts not yet run (veiled) and the part running now (outlined). */
  pass(order: number[], step: Step): { veil: { rect: Rect; g: number }[]; current: { rect: Rect; g: number } | null } {
    const at = new Map<number, number>();
    order.forEach((l, i) => { if (!at.has(l)) at.set(l, i); });
    const veil: { rect: Rect; g: number }[] = [];
    let current: { rect: Rect; g: number } | null = null;
    for (const f of this.layout.frames) {
      const block = f.kind === "block" && /\.\d+$/.test(f.node.path);
      const part = (f.kind === "attention" || f.kind === "mlp") && /\.\d+\.[^.]+$/.test(f.node.path);
      if (!block && !part) continue;
      const i = at.get(layerOf(f.node.path)), sub = f.kind === "mlp" ? 2 : 0;
      if (block && (i === undefined || i > step.index)) veil.push({ rect: f, g: f.group });
      if (part && i === step.index && sub > step.sub) veil.push({ rect: f, g: f.group });
      if (i === step.index && (step.sub === 3 ? block : part && (sub === 2) === (step.sub === 2))) current = { rect: f, g: f.group };
    }
    // Before the first layer the embedding is running; after the last, the output head.
    const end = step.index < 0 ? "embedding" : step.index >= order.length ? "lm_head" : null;
    const f = end && (this.layout.frames.find((x) => x.kind === end) ?? this.layout.frames.find((x) => x.label === "embedding = lm_head"));
    if (f) current = { rect: f, g: f.group };
    return { veil, current };
  }

  /** The way a pass travels from one point to a later one, as hops of the computation in running order, each hop
   *  many lines in parallel. In each layer the stream (the norm before attention) feeds every head's rows of q,
   *  each head writes through its columns of o back to the stream (the norm before the MLP), which feeds the
   *  strongest neurons' rows of gate (up, without one), whose columns of down write to the layer's exit. A line is as strong as its
   *  head or neuron fired, relative to the strongest, times its share of that unit's signal. Once the layer's flow maps
   *  (|W x| per cell) have come, each unit sits at the cell of its band that carried most, gathers lines from the
   *  stream entries that fed it most and sends lines to those it wrote most; before, it sits at the band's middle
   *  and links to the stream's largest entry.
   *  `ends` are the row of the token read in the embedding and of the token about to be chosen in the unembedding. */
  route(order: number[], from: Step, to: Step, activity: Activity, ends: { start?: At; end?: At }): Hop[] {
    // A unit sits at the cell of its band that carried most; `links` are the stream entries it read or wrote most.
    type Unit = { unit: number; w: number; at: At; links: { dim?: number; w: number }[] };
    type Station = { step: Step } & ({ units: Unit[] } | { stream: (dim?: number) => At } | { at: At });
    const strongest = (v: Float32Array | undefined, most: number) => {
      if (!v) return [];
      // The `most` largest by size: find the cut with a native sort of the sizes, then order only those above it.
      const mags = new Float32Array(v.length);
      for (let i = 0; i < v.length; i++) mags[i] = v[i] < 0 ? -v[i] : v[i];
      const cut = most >= v.length ? 0 : mags.slice().sort()[v.length - most];
      const idx: number[] = [];
      for (let i = 0; i < v.length; i++) if (mags[i] >= cut) idx.push(i);
      idx.sort((i, j) => mags[j] - mags[i]);
      idx.length = Math.min(idx.length, most);
      const top = mags[idx[0]] || 1;
      return idx.map((i) => ({ i, w: Math.abs(v[i]) / top })).filter((u) => u.w >= KEEP);
    };
    const matrix = (layer: number, roles: string[]) => {
      for (const role of roles) {
        const p = this.layout.placed.find((q) => q.node.role === role && layerOf(q.node.path) === layer && q.groups);
        if (p) return p;
      }
      return undefined;
    };
    const cell = (p: Placed, row: number, col: number): At => {
      const piece = p.pieces.find((q) => row >= q.r0 && row < q.r1) ?? p.pieces[0], [x, y, w, h] = cellRect(p, piece, row, col);
      return { x: x + w / 2, y: y + h / 2, g: p.group };
    };
    const units = (step: Step, p: Placed | undefined, top: { i: number; w: number }[], fallback: Rect | undefined, g: number): Station[] => {
      if (!p || !top.length) return p ? [{ step, at: centre(matrixRect(p), p.group) }] : fallback ? [{ step, at: centre(fallback, g) }] : [];
      const reads = p.node.role !== "o" && p.node.role !== "down"; // q, gate and up read the stream; o and down write it
      return [{ step, units: top.map(({ i, w }) => {
        const found = activity.peaks(p, i, LINKS);
        if (!found.length) return { unit: i, w, at: centre(groupRect(p, i), p.group), links: [{ w: 1 }] };
        const stored = (r: number, c: number) => Math.floor((p.node.in_axis === 0) === reads ? r : c); // the entry of the stream at a cell
        return { unit: i, w, at: cell(p, ...found[0].at), links: found.map(({ at: [r, c], w }) => ({ dim: stored(r, c), w })) };
      }) }];
    };
    // The stream as a norm reads it: a point per entry, the largest by default.
    const stream = (step: Step, norm: Placed | undefined, r: Rect | undefined, g: number): Station[] => {
      if (!norm) return r ? [{ step, at: centre(r, g) }] : [];
      const largest = activity.streamPeak(norm), n = Math.max(norm.rows, norm.cols);
      return [{ step, stream: (dim) => { const d = Math.min(n - 1, dim ?? largest ?? n >> 1); return norm.rows === 1 ? cell(norm, 0, d + 0.5) : cell(norm, d + 0.5, 0); } }];
    };
    const outer = (step: Step, kind: string, given?: At): Station[] => {
      if (given) return [{ step, at: given }];
      const f = this.layout.frames.find((x) => x.kind === kind) ?? this.layout.frames.find((x) => x.kind === "embedding");
      return f ? [{ step, at: centre(f, f.group) }] : [];
    };
    // Each station carries the point of the pass at which it has run: the stream before attention is sub -1.
    const stations = (index: number, sub: number): Station[] => {
      const at = (s: number): Step => ({ index, sub: s });
      if (index < 0) return outer(at(3), "embedding", ends.start);
      if (index >= order.length) return outer(at(3), "lm_head", ends.end);
      const layer = order[index], parts = layerParts(this.layout, layer), g = this.layout.frames.find((f) => f.kind === "block" && layerOf(f.node.path) === layer)?.group ?? -1;
      const u = activity.units(layer), heads = strongest(u.heads, HEADS), neurons = strongest(u.neurons, NEURONS);
      if (sub === 0) return [...stream(at(-1), parts.norms.in, parts.inNorm, g), ...units(at(0), matrix(layer, ["q"]), heads, parts.attention, g)];
      if (sub === 1) return [...units(at(1), matrix(layer, ["o"]), heads, undefined, g), ...stream(at(1), parts.norms.mid, parts.midNorm, g)];
      if (sub === 2) return units(at(2), matrix(layer, ["gate", "gate_up", "up"]), neurons, parts.mlp, g);
      // The layer's exit: beside down, on down's own card (in the tower each step of a layer is a card of its own).
      const down = matrix(layer, ["down"]), d = down && matrixRect(down), b = parts.block;
      const exit = d ? { x: d.x + d.w, y: d.y + d.h / 2, g: down!.group } : b ? { x: b.x + b.w, y: b.y + b.h / 2, g } : null;
      return [...units(at(3), down, neurons, undefined, g), ...(exit ? [{ step: at(3), at: exit }] : [])];
    };
    const path: Station[] = [];
    path.push(...stations(from.index, from.sub).slice(-1)); // where the pass stood
    for (let i = Math.max(from.index, -1); i <= Math.min(to.index, order.length); i++) {
      for (const sub of i < 0 || i >= order.length ? [3] : [0, 1, 2, 3]) {
        if ((i > from.index || sub > from.sub) && (i < to.index || (i === to.index && sub <= to.sub))) path.push(...stations(i, sub));
      }
    }
    // Where a line meets a station: a fixed point, or the stream at the entry a unit read or wrote.
    const meet = (st: Station, dim?: number): At => ("at" in st ? st.at : "stream" in st ? st.stream(dim) : st.units[0].at);
    const hops: Hop[] = [];
    for (let k = 1; k < path.length; k++) {
      const a = path[k - 1], b = path[k];
      let lines: Hop["lines"];
      if ("units" in a && "units" in b) { // a unit to itself (q to o, gate to down)
        const same = new Map(b.units.map((y) => [y.unit, y]));
        lines = a.units.flatMap((x) => { const y = same.get(x.unit); return y ? [{ a: x.at, b: y.at, w: x.w }] : []; });
      } else if ("units" in b) lines = b.units.flatMap((y) => y.links.map((l) => ({ a: meet(a, l.dim), b: y.at, w: y.w * l.w }))); // each unit gathers from the stream
      else if ("units" in a) lines = a.units.flatMap((x) => x.links.map((l) => ({ a: x.at, b: meet(b, "stream" in b ? l.dim : undefined), w: x.w * l.w }))); // and writes back to it
      else lines = [{ a: meet(a), b: meet(b), w: 1 }];
      hops.push({ lines, step: b.step });
    }
    return hops;
  }

  /** Where edits act on the map: the layers the latest order leaves out, the neurons' columns of down, heads' of o. */
  marks(edits: Edit[]): { rect: Rect; g: number }[] {
    const out: { rect: Rect; g: number }[] = [];
    const order = edits.filter((e) => e.kind === "layers").at(-1)?.order;
    if (order) {
      for (const f of this.layout.frames) {
        if (f.kind === "block" && /\.\d+$/.test(f.node.path) && !order.includes(layerOf(f.node.path))) out.push({ rect: f, g: f.group });
      }
    }
    for (const e of edits) {
      if (e.kind === "activation" && e.cols) {
        const p = this.layout.placed.find((q) => q.node.path === e.target && q.groups);
        if (!p?.groups) continue;
        // The edit's feature range, in whole groups for heads (columns of o_proj) and neurons (size 1).
        const a = groupRect(p, Math.floor(e.cols[0] / p.groups.size)), b = groupRect(p, Math.ceil(e.cols[1] / p.groups.size) - 1);
        const x = Math.min(a.x, b.x), y = Math.min(a.y, b.y);
        out.push({ rect: { x, y, w: Math.max(a.x + a.w, b.x + b.w) - x, h: Math.max(a.y + a.h, b.y + b.h) - y }, g: p.group });
      }
    }
    return out;
  }
}
