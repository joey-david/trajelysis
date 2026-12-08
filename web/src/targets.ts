// Where each edit lies on the map, so it can be marked: the layer a skip removes, the neurons or heads it scales.

import type { Edit } from "./api";
import { type Frame, type Layout, type Placed, pieceSize } from "./layout";
import { cellRect } from "./overlay";
import type { Rect } from "./view";

export const layerOf = (path: string) => {
  const m = path.match(/layers\.(\d+)(\.|$)/);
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

  private block(layer: number): Frame | undefined {
    return this.layout.frames.find((f) => f.kind === "block" && layerOf(f.node.path) === layer && !/layers\.\d+\./.test(f.node.path));
  }

  /** Where an edit acts on the map: the layer a skip removes, the down_proj columns of neurons, o_proj's for heads. */
  marks(edits: Edit[]): { rect: Rect; g: number }[] {
    const out: { rect: Rect; g: number }[] = [];
    for (const e of edits) {
      if (e.kind === "skip") {
        const b = this.block(layerOf(e.target));
        if (b) out.push({ rect: b, g: b.group });
      } else if (e.kind === "activation" && e.cols) {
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
