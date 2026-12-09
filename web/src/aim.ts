// What the pointer points at, at the level that fits the zoom: a module that does not yet fill the screen (a block,
// its attention, one matrix), and inside a matrix that does, a single weight, a head's or neuron's band, or, in the
// margin beside it, a whole input or output line of weights. The map outlines it; a click flies to a module or
// opens the editor on the rest.

import { type Frame, type Layout, type Piece, type Placed, pieceSize } from "./layout";
import { cellRect } from "./overlay";
import type { Space } from "./space";
import { groupRect } from "./targets";
import type { Rect } from "./view";

export type Aim =
  | { kind: "part"; frame: Frame }
  | { kind: "weight"; p: Placed; piece: Piece; row: number; col: number }
  | { kind: "unit"; p: Placed; index: number } // a head's or neuron's band
  | { kind: "line"; p: Placed; piece: Piece; axis: 0 | 1; index: number } // a row (axis 0) or column of the tensor as stored
  | { kind: "matrix"; p: Placed };

const MARGIN = 22; // px beside an open matrix where a row or column is picked whole
const FINE = 7; // px a weight must be on screen to be picked alone

/** The innermost frames around a map point, outermost first. */
export function framesAt(layout: Layout, x: number, y: number): Frame[] {
  return layout.frames.filter((f) => f.kind !== "stack" && x >= f.x && x < f.x + f.w && y >= f.y && y < f.y + f.h)
    .sort((a, b) => a.depth - b.depth || b.w * b.h - a.w * a.h);
}

/** A module is open once it covers most of the screen: then its parts (or a matrix's weights, units and lines)
 *  are what you point at. */
const opens = (w: number, h: number, space: Space) => Math.min(w, space.width) * Math.min(h, space.height) > 0.55 * space.width * space.height;

/** `focused` is the module last flown to by a click: it and what holds it count as open. */
export function aimAt(layout: Layout, space: Space, px: number, py: number, focused: Frame | null = null): Aim | null {
  // The first module out from the whole model that is neither open nor holding the one last flown to.
  const holds = (f: Frame) => !!focused && (f === focused || focused.node.path.startsWith(`${f.node.path}.`));
  const part = (x: number, y: number, scale: number) => framesAt(layout, x, y).find((f) => !holds(f) && !opens(f.w * scale, f.h * scale, space));
  const hit = space.pick(px, py);
  if (!hit) { // between matrices: a line beside an open one, or the module around the gap (on the flat map)
    if (space.mode !== "2d") return null;
    const line = beside(layout, space, px, py), [mx, my] = space.view.worldAt(px, py), frame = part(mx, my, space.view.s);
    return line ?? (frame ? { kind: "part", frame } : null);
  }
  const { placed: p, piece, row, col, scale } = hit;
  const [cx, cy, cw, ch] = cellRect(p, piece, row, col);
  const frame = part(cx + cw / 2, cy + ch / 2, scale);
  if (frame) return { kind: "part", frame };
  if (space.mode !== "2d") return null;
  if (Math.min(cw, ch) * scale >= FINE) return { kind: "weight", p, piece, row, col };
  if (p.groups && ["neuron", "head", "kv head"].includes(p.groups.label)) return { kind: "unit", p, index: Math.floor((p.groups.axis === 0 ? row : col) / p.groups.size) };
  return { kind: "matrix", p };
}

/** In the margin of an open matrix: the row or column of weights level with the pointer. */
function beside(layout: Layout, space: Space, px: number, py: number): Aim | null {
  const view = space.view;
  for (const p of layout.placed) {
    for (const piece of p.pieces) {
      const [w, h] = pieceSize(p, piece);
      const [sx, sy] = view.screenOf(piece.x, piece.y), sw = w * view.s, sh = h * view.s;
      if (!opens(sw, sh, space) && !(sw > 0.4 * space.width || sh > 0.4 * space.height)) continue; // a margin only beside a large matrix
      const level = py >= sy && py < sy + sh && (px >= sx - MARGIN && px < sx || px >= sx + sw && px < sx + sw + MARGIN);
      const under = px >= sx && px < sx + sw && (py >= sy - MARGIN && py < sy || py >= sy + sh && py < sy + sh + MARGIN);
      if (!level && !under) continue;
      const [mx, my] = view.worldAt(px, py);
      // Along the screen's x or y, in the tensor's rows or columns (a transposed matrix runs its rows along x).
      const alongX = under, runsRows = alongX === p.transpose;
      const offset = alongX ? mx - piece.x : my - piece.y;
      const index = runsRows ? piece.r0 + Math.floor(offset / p.rowScale) : Math.floor(offset / p.colScale);
      if (runsRows ? index >= piece.r1 : index >= p.cols) continue;
      return { kind: "line", p, piece, axis: runsRows ? 0 : 1, index };
    }
  }
  return null;
}

/** The rectangle to outline for an aim, and its plate. */
export function aimRect(a: Aim): { rect: Rect; g: number } {
  if (a.kind === "part") return { rect: a.frame, g: a.frame.group };
  if (a.kind === "weight") { const [x, y, w, h] = cellRect(a.p, a.piece, a.row, a.col); return { rect: { x, y, w, h }, g: a.p.group }; }
  if (a.kind === "unit") return { rect: groupRect(a.p, a.index), g: a.p.group };
  if (a.kind === "line") {
    const [w, h] = pieceSize(a.p, a.piece);
    const [x, y, cw, ch] = cellRect(a.p, a.piece, a.axis === 0 ? a.index : a.piece.r0, a.axis === 1 ? a.index : 0);
    const alongX = (a.axis === 0) === a.p.transpose; // the line is a column on screen
    return { rect: alongX ? { x, y: a.piece.y, w: cw, h } : { x: a.piece.x, y, w, h: ch }, g: a.p.group };
  }
  const piece = a.p.pieces[0], [w, h] = pieceSize(a.p, piece);
  return { rect: { x: piece.x, y: piece.y, w, h }, g: a.p.group };
}

export const sameAim = (a: Aim | null, b: Aim | null) => JSON.stringify(a && key(a)) === JSON.stringify(b && key(b));
const key = (a: Aim) => a.kind === "part" ? [a.kind, a.frame.node.path] : a.kind === "weight" ? [a.kind, a.p.tensor, a.row, a.col]
  : a.kind === "unit" ? [a.kind, a.p.tensor, a.index] : a.kind === "line" ? [a.kind, a.p.tensor, a.axis, a.index] : [a.kind, a.p.tensor];
