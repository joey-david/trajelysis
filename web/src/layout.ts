// Where every tensor sits on the map, in weight units: one unit per weight, so areas match parameter counts and
// the deepest zoom shows single weights. The y axis points down.
//
// For the 3D view each layer, and each part outside the layers, is a group that moves as one card: cards are
// centred on the z axis and stacked along it in forward-pass order, embedding at the back.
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
  group: number; // index into Layout.groups; -1 for none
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
  group: number;
}

export interface Group {
  path: string;
  x: number; // its rectangle on the flat map
  y: number;
  w: number;
  h: number;
  offset: [number, number, number]; // its 3D place minus its flat place
}

export interface Layout {
  placed: Placed[];
  frames: Frame[];
  groups: Group[];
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

/** The map rectangle [x, y, w, h] of rows r0..r1 and columns c0..c1 of a piece. */
export function regionRect(p: Placed, piece: Piece, r0: number, r1: number, c0: number, c1: number): [number, number, number, number] {
  const along0 = (r0 - piece.r0) * p.rowScale, alongW = (r1 - r0) * p.rowScale;
  const across0 = c0 * p.colScale, acrossW = (c1 - c0) * p.colScale;
  return p.transpose ? [piece.x + along0, piece.y + across0, alongW, acrossW] : [piece.x + across0, piece.y + along0, acrossW, alongW];
}

/** The weight [row, col] at map point (x, y), if it falls on this piece. */
export function cellAt(p: Placed, piece: Piece, x: number, y: number): [number, number] | null {
  const [w, h] = pieceSize(p, piece);
  if (x < piece.x || y < piece.y || x >= piece.x + w || y >= piece.y + h) return null;
  const along = p.transpose ? x - piece.x : y - piece.y, across = p.transpose ? y - piece.y : x - piece.x;
  return [Math.min(piece.r1 - 1, piece.r0 + Math.floor(along / p.rowScale)), Math.min(p.cols - 1, Math.floor(across / p.colScale))];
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
          pieces, groups: node.groups, tied: ref.tied, group: -1 });
        out.frames.push({ node, label: labelOf(node), kind: node.kind, depth, x, y, w: this.w, h: this.h, group: -1 });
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
      out.frames.push({ node, label: labelOf(node), kind: node.kind, depth, x, y, w: this.w, h: this.h, group: -1 });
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
  const out: Layout = { placed: [], frames: [], groups: [], bounds: { x: 0, y: 0, w: map.w, h: map.h } };
  map.place(0, 0, out, 0);
  stackPlates(out, stack);
  // A tied output head reads the embedding table: mark it on the table rather than drawing it twice.
  if (head && head.tensors[0]?.tied) {
    const table = out.placed.find((p) => p.tensor === head.tensors[0].tensor);
    if (table) table.label = "embedding = lm_head";
    const f = out.frames.find((fr) => fr.node === embed);
    if (f) f.label = "embedding = lm_head";
  }
  return out;
}

// Within a layer, the order in which its parts act on the residual stream: each step is its own card in 3D.
const STEP: Record<string, number> = {
  input_layernorm: 0, q_proj: 1, k_proj: 1, v_proj: 1, q_norm: 1, k_norm: 1, o_proj: 2,
  post_attention_layernorm: 3, gate_proj: 4, up_proj: 4, down_proj: 5,
};

/** Make the cards of the 3D view: each step of each layer (norm, q k v, o, norm, gate and up, down), and each
 *  top-level part, centred on the z axis and stacked back to front in forward-pass order. */
function stackPlates(out: Layout, stack: ModelNode | undefined): void {
  const blocks = out.frames.filter((f) => f.kind === "block" && stack && f.node.path.startsWith(`${stack.path}.`));
  const parts = out.frames.filter((f) => f.depth === 0 && f.kind !== "stack");
  const step = Math.round(0.07 * Math.max(1, ...blocks.map((f) => f.w)));
  const layerGap = 7 * step; // six steps and a gap
  const inside = (path: string, root: string) => path === root || path.startsWith(`${root}.`);
  const card = (path: string, items: Placed[], z: number): Group => {
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    for (const p of items) for (const piece of p.pieces) {
      const [w, h] = pieceSize(p, piece);
      x0 = Math.min(x0, piece.x); y0 = Math.min(y0, piece.y); x1 = Math.max(x1, piece.x + w); y1 = Math.max(y1, piece.y + h);
    }
    return { path, x: x0, y: y0, w: x1 - x0, h: y1 - y0, offset: [-(x0 + x1) / 2, -(y0 + y1) / 2, z] };
  };
  const groups: Group[] = [];
  const add = (g: Group, items: Placed[]) => { for (const p of items) p.group = groups.length; groups.push(g); };
  const below = parts.filter((f) => f.kind === "embedding"), above = parts.filter((f) => f.kind !== "embedding");
  below.forEach((f, i) => { const items = out.placed.filter((p) => inside(p.node.path, f.node.path)); add(card(f.node.path, items, -(i + 1.5) * layerGap), items); });
  blocks.forEach((f, i) => {
    const items = out.placed.filter((p) => inside(p.node.path, f.node.path));
    const steps = new Map<number, Placed[]>();
    for (const p of items) {
      const k = STEP[p.node.path.slice(p.node.path.lastIndexOf(".") + 1)] ?? 0;
      steps.set(k, [...(steps.get(k) ?? []), p]);
    }
    for (const k of [...steps.keys()].sort((a, b) => a - b)) add(card(`${f.node.path}#${k}`, steps.get(k)!, i * layerGap + k * step), steps.get(k)!);
  });
  above.forEach((f, i) => { const items = out.placed.filter((p) => inside(p.node.path, f.node.path)); add(card(f.node.path, items, (blocks.length + 0.5 + i) * layerGap), items); });
  out.groups = groups;
  // A matrix's outline goes with its card; a module's (layer, attention, mlp) with its first card.
  for (const f of out.frames) {
    const own = out.placed.filter((p) => inside(p.node.path, f.node.path)).map((p) => p.group).filter((g) => g >= 0);
    f.group = own.length ? Math.min(...own) : -1;
  }
}
