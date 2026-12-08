// What a click on the map selects, from the finest thing under the cursor to the whole layer, and where each
// edit lies on the map so it can be marked.

import type { Edit } from "./api";
import { type Frame, type Layout, type Placed, pieceSize } from "./layout";
import { cellRect } from "./overlay";
import type { Pick } from "./space";
import type { Rect } from "./view";

export type Target =
  | { kind: "weight"; tensor: string; row: number; col: number; rect: Rect; g: number }
  | { kind: "neuron" | "head"; layer: number; index: number; rect: Rect; g: number }
  | { kind: "tensor"; tensor: string; rows: number; cols: number; label: string; rect: Rect; g: number }
  | { kind: "layer"; layer: number; rect: Rect; g: number };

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

function tensorRect(p: Placed): Rect {
  const xs = p.pieces.map((q) => [q.x, q.y, ...pieceSize(p, q)]);
  const x0 = Math.min(...xs.map((r) => r[0])), y0 = Math.min(...xs.map((r) => r[1]));
  const x1 = Math.max(...xs.map((r) => r[0] + r[2])), y1 = Math.max(...xs.map((r) => r[1] + r[3]));
  return { x: x0, y: y0, w: x1 - x0, h: y1 - y0 };
}

export class Targets {
  constructor(private layout: Layout) {}

  private block(layer: number): Frame | undefined {
    return this.layout.frames.find((f) => f.kind === "block" && layerOf(f.node.path) === layer && !/layers\.\d+\./.test(f.node.path));
  }

  /** Everything a click selects, finest first. A single weight only when it is big enough to aim at. */
  at(hit: Pick): Target[] {
    const p = hit.placed, out: Target[] = [];
    const cell = cellRect(p, hit.piece, hit.row, hit.col);
    if (Math.min(cell[2], cell[3]) * hit.scale >= 3) {
      out.push({ kind: "weight", tensor: p.tensor, row: hit.row, col: hit.col, rect: { x: cell[0], y: cell[1], w: cell[2], h: cell[3] }, g: p.group });
    }
    const layer = layerOf(p.node.path), g = p.groups;
    // Neurons are MLP units; heads are query heads, editable where q_proj's rows or o_proj's columns are drawn.
    if (g && layer >= 0 && (g.label === "neuron" || g.label === "head")) {
      const index = Math.floor((g.axis === 0 ? hit.row : hit.col) / g.size);
      out.push({ kind: g.label === "neuron" ? "neuron" : "head", layer, index, rect: groupRect(p, index), g: p.group });
    }
    out.push({ kind: "tensor", tensor: p.tensor, rows: p.rows, cols: p.cols, label: p.node.path, rect: tensorRect(p), g: p.group });
    const block = this.block(layer);
    if (block) out.push({ kind: "layer", layer, rect: block, g: block.group });
    return out;
  }

  /** Neuron `index` of a layer, located on its down_proj column. */
  neuron(layer: number, index: number): Target | null {
    const p = this.layout.placed.find((q) => q.groups?.label === "neuron" && layerOf(q.node.path) === layer && q.node.path.endsWith("down_proj"));
    return p ? { kind: "neuron", layer, index, rect: groupRect(p, index), g: p.group } : null;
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
