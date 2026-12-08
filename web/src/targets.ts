// Where each edit lies on the map, so it can be marked: the layers left out, the neurons or heads it scales.

import type { Step } from "./activity";
import type { Edit } from "./api";
import { type Layout, type Placed, pieceSize } from "./layout";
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
