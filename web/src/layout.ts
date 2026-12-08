// Where every tensor sits on the map, in weight units: one unit per weight, so areas match parameter counts and
// the deepest zoom shows single weights. The y axis points down.
//
// Matrices that share an axis are lined up along it. In a block, q, k and v are drawn transposed so that each
// head is a vertical band, directly above the same head's columns of o; gate and up are transposed so that MLP
// neuron i is one vertical line through gate, up and down. Norm gains sit beside the axis they scale.

import { type Groups, type ModelNode, type Structure, matrixShape } from "./types";

export interface Piece {
  r0: number; // rows r0..r1 of the tensor
  r1: number;
  x: number; // their top-left corner on the map
  y: number;
}

export interface Placed {
  tensor: string;
  node: ModelNode;
  label: string;
  rows: number;
  cols: number;
  transpose: boolean; // rows run along x
  rowScale: number; // map units per weight along the tensor's rows and columns (vectors are thickened)
  colScale: number;
  pieces: Piece[]; // tall tables wrap into columns
  groups?: Groups;
  tied: boolean;
}

export interface Frame {
  node: ModelNode;
  label: string;
  kind: string;
  depth: number;
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface Layout {
  placed: Placed[];
  frames: Frame[];
  bounds: { x: number; y: number; w: number; h: number };
}

interface Box {
  w: number;
  h: number;
  place(x: number, y: number, out: Layout, depth: number): void;
}

const ROLE: Record<string, string> = {
  q_proj: "q", k_proj: "k", v_proj: "v", o_proj: "o", gate_proj: "gate", up_proj: "up", down_proj: "down",
  input_layernorm: "norm", post_attention_layernorm: "norm", q_norm: "q norm", k_norm: "k norm",
  embed_tokens: "embedding", lm_head: "lm_head", self_attn: "attention", mlp: "mlp",
};

const leaf = (path: string) => path.slice(path.lastIndexOf(".") + 1);
export const labelOf = (node: ModelNode) => ROLE[leaf(node.path)] ?? (node.kind === "block" ? node.name : leaf(node.path) || node.name);

export function pieceSize(p: Placed, piece: Piece): [number, number] {
  const along = (piece.r1 - piece.r0) * p.rowScale, across = p.cols * p.colScale;
  return p.transpose ? [along, across] : [across, along];
}

export function buildLayout(s: Structure): Layout {
  const hidden = Number(s.model.config.hidden_size ?? 1024);
  const gap = Math.round(hidden * 0.08);
  const thick = Math.max(8, Math.round(hidden / 20));

  /* ---------- boxes ---------- */

  const matrix = (node: ModelNode, opts: { transpose?: boolean; wrap?: number } = {}): Box | null => {
    const ref = node.tensors.find((t) => t.role === "weight") ?? node.tensors[0];
    if (!ref) return null;
    const [rows, cols] = matrixShape(s.tensors[ref.tensor].shape);
    const vector = rows === 1;
    const transpose = Boolean(opts.transpose);
    const rowScale = vector ? thick : 1, colScale = 1;
    // Wrap tall tables (the embedding) into side-by-side columns no taller than `wrap`.
    const per = opts.wrap && !transpose ? Math.max(1, Math.floor(opts.wrap / rowScale)) : rows;
    const n = Math.ceil(rows / per);
    const pw = transpose ? per * rowScale : cols * colScale, ph = transpose ? cols * colScale : Math.min(rows, per) * rowScale;
    return {
      w: n * pw + (n - 1) * gap,
      h: ph,
      place(x, y, out, depth) {
        const pieces: Piece[] = [];
        for (let i = 0; i < n; i++) pieces.push({ r0: i * per, r1: Math.min(rows, (i + 1) * per), x: x + i * (pw + gap), y });
        out.placed.push({ tensor: ref.tensor, node, label: labelOf(node), rows, cols, transpose, rowScale, colScale,
          pieces, groups: node.groups, tied: ref.tied });
        out.frames.push({ node, label: labelOf(node), kind: node.kind, depth, x, y, w: this.w, h: this.h });
      },
    };
  };

  const line = (boxes: (Box | null)[], dir: "row" | "col", space = gap): Box => {
    const bs = boxes.filter((b): b is Box => b !== null);
    const main = bs.reduce((a, b) => a + (dir === "row" ? b.w : b.h), 0) + space * Math.max(0, bs.length - 1);
    const cross = Math.max(0, ...bs.map((b) => (dir === "row" ? b.h : b.w)));
    return {
      w: dir === "row" ? main : cross,
      h: dir === "row" ? cross : main,
      place(x, y, out, depth) {
        let at = 0;
        for (const b of bs) {
          b.place(dir === "row" ? x + at : x, dir === "row" ? y : y + at, out, depth);
          at += (dir === "row" ? b.w : b.h) + space;
        }
      },
    };
  };

  const framed = (node: ModelNode, inner: Box, pad = gap): Box => ({
    w: inner.w + 2 * pad,
    h: inner.h + 2 * pad,
    place(x, y, out, depth) {
      out.frames.push({ node, label: labelOf(node), kind: node.kind, depth, x, y, w: this.w, h: this.h });
      inner.place(x + pad, y + pad, out, depth + 1);
    },
  });

  const child = (node: ModelNode, name: string) => node.children.find((c) => leaf(c.path) === name);

  // Shift a box down, so a norm strip starts level with the matrix inside the next frame.
  const inset = (box: Box | null, top: number): Box | null => box && {
    w: box.w,
    h: box.h + top,
    place(x, y, out, depth) { box.place(x, y + top, out, depth); },
  };

  // A module we have no arrangement for: its own tensors, then its children, in a row.
  const generic = (node: ModelNode): Box | null => {
    const own = node.tensors.length && node.kind !== "module" ? matrix(node) : null;
    const kids = node.children.map(generic).filter((b): b is Box => b !== null);
    if (own && !kids.length) return own;
    if (!own && !kids.length) return null;
    return framed(node, line([own, ...kids], "row"));
  };

  const attention = (node: ModelNode): Box | null => {
    const [q, k, v, o] = ["q_proj", "k_proj", "v_proj", "o_proj"].map((n) => child(node, n));
    if (!q || !k || !v || !o) return generic(node);
    // q and k norms scale each head's dimensions; they sit beside k and v, out of the way of the hidden axis.
    const norms = ["q_norm", "k_norm"].map((n) => child(node, n)).filter((n): n is ModelNode => !!n).map((n) => matrix(n));
    return framed(node, line([
      matrix(q, { transpose: true }),
      line([matrix(k, { transpose: true }), matrix(v, { transpose: true }), norms.length ? line(norms, "col") : null], "row"),
      matrix(o),
    ], "col"));
  };

  const mlp = (node: ModelNode): Box | null => {
    const [g, u, d] = ["gate_proj", "up_proj", "down_proj"].map((n) => child(node, n));
    if (!g || !u || !d) return generic(node);
    return framed(node, line([matrix(g, { transpose: true }), matrix(u, { transpose: true }), matrix(d)], "col"));
  };

  const block = (node: ModelNode): Box | null => {
    const attn = node.children.find((c) => c.kind === "attention");
    const ff = node.children.find((c) => c.kind === "mlp");
    if (!attn || !ff) return generic(node);
    const norm = (name: string) => {
      const n = child(node, name);
      return n ? inset(matrix(n, { transpose: true }), gap) : null; // a vertical strip level with the axis it scales
    };
    return framed(node, line([norm("input_layernorm"), attention(attn), norm("post_attention_layernorm"), mlp(ff)], "row"));
  };

  /* ---------- the whole model ---------- */

  const all: ModelNode[] = [];
  const walk = (n: ModelNode) => { all.push(n); n.children.forEach(walk); };
  walk(s.root);
  const stack = all.find((n) => n.kind === "stack" && n.children.some((c) => c.kind === "block"));
  const blocks = (stack?.children ?? []).map(block).filter((b): b is Box => b !== null);
  const inStack = (n: ModelNode) => stack && n.path.startsWith(`${stack.path}.`);
  const embed = all.find((n) => n.kind === "embedding" && !inStack(n));
  const head = all.find((n) => n.kind === "lm_head");
  const finalNorm = all.find((n) => n.kind === "norm" && !inStack(n));
  const others = s.root.children.flatMap((c) => (c.kind === "module" ? c.children : [c]))
    .filter((n) => n !== stack && n !== embed && n !== head && n !== finalNorm && n.params > 0)
    .map(generic);

  // Lay blocks out in rows, choosing how many per row to make the whole map about 16:9.
  let grid: Box = line([], "row");
  if (blocks.length) {
    const bw = Math.max(...blocks.map((b) => b.w)), bh = Math.max(...blocks.map((b) => b.h));
    const embedArea = embed ? s.tensors[embed.tensors[0].tensor].params : 0;
    let best = 1, bestErr = Infinity;
    for (let c = 1; c <= blocks.length; c++) {
      const h = Math.ceil(blocks.length / c) * (bh + gap);
      const w = c * (bw + gap) + embedArea / h;
      const err = Math.abs(Math.log(w / h / 1.8));
      if (err < bestErr) { bestErr = err; best = c; }
    }
    const rows: Box[] = [];
    for (let i = 0; i < blocks.length; i += best) rows.push(line(blocks.slice(i, i + best), "row"));
    grid = line(rows, "col");
  }
  const tall = Math.max(grid.h, hidden * 4);
  const parts = [
    embed ? matrix(embed, { wrap: tall }) : null,
    stack ? framed(stack, grid) : null,
    finalNorm ? matrix(finalNorm, { transpose: true }) : null,
    head && !head.tensors[0]?.tied ? matrix(head, { wrap: tall }) : null,
    ...others,
  ];
  const map = line(parts, "row", gap * 4);
  const out: Layout = { placed: [], frames: [], bounds: { x: 0, y: 0, w: map.w, h: map.h } };
  map.place(0, 0, out, 0);
  // A tied output head reads the embedding table: mark it on the table rather than drawing it twice.
  if (head && head.tensors[0]?.tied) {
    const table = out.placed.find((p) => p.tensor === head.tensors[0].tensor);
    if (table) table.label = "embedding = lm_head";
    const f = out.frames.find((fr) => fr.node === embed);
    if (f) f.label = "embedding = lm_head";
  }
  return out;
}
