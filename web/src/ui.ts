// The few controls around the map: where you are, what is under the cursor, search, and download progress.

import { type Frame, type Layout, type Piece, type Placed, labelOf, pieceSize } from "./layout";
import { cellRect, formatValue } from "./overlay";
import type { Tiles } from "./tiles";
import type { Structure } from "./types";
import type { Rect, View } from "./view";

const $ = <T extends HTMLElement>(sel: string) => document.querySelector(sel) as T;
const escape = (s: string) => s.replace(/[&<>"]/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[ch]!);
const compact = (n: number) => (n >= 1e9 ? `${(n / 1e9).toFixed(2)}B` : n >= 1e6 ? `${(n / 1e6).toFixed(1)}M` : n >= 1e3 ? `${(n / 1e3).toFixed(1)}k` : `${n}`);

export interface Hit {
  placed: Placed;
  piece: Piece;
  row: number;
  col: number;
}

const frameName = (f: Frame) => (f.kind === "block" ? `layer ${f.label}` : f.label);

export class Ui {
  private fly: (r: Rect, select: boolean) => void = () => {};
  private pending = 0;

  constructor(private s: Structure, private layout: Layout, private tiles: Tiles) {
    const m = s.model;
    $("#model").innerHTML = `<b>${escape(m.ref)}</b><span>${compact(m.params)} weights</span>`;
  }

  onFly(f: (r: Rect, select: boolean) => void): void { this.fly = f; }

  /** The frames containing a map point, outermost first. */
  framesAt(x: number, y: number): Frame[] {
    return this.layout.frames.filter((f) => x >= f.x && x < f.x + f.w && y >= f.y && y < f.y + f.h)
      .sort((a, b) => a.depth - b.depth || b.w * b.h - a.w * a.h);
  }

  hit(x: number, y: number): Hit | null {
    for (const p of this.layout.placed) {
      for (const piece of p.pieces) {
        const [w, h] = pieceSize(p, piece);
        if (x < piece.x || y < piece.y || x >= piece.x + w || y >= piece.y + h) continue;
        const along = p.transpose ? x - piece.x : y - piece.y, across = p.transpose ? y - piece.y : x - piece.x;
        const row = Math.min(piece.r1 - 1, piece.r0 + Math.floor(along / p.rowScale));
        return { placed: p, piece, row, col: Math.min(p.cols - 1, Math.floor(across / p.colScale)) };
      }
    }
    return null;
  }

  /** The breadcrumb of what surrounds the centre of the screen; each part flies to that module. */
  crumbs(view: View): void {
    // Only modules that fill much of the screen: the ones you are inside.
    const frames = this.framesAt(view.cx, view.cy).filter((f) => f.w * view.s > 0.5 * view.width || f.h * view.s > 0.5 * view.height);
    const nav = $("#crumbs");
    const parts = [`<button data-i="-1">${escape(this.s.model.ref.split("/").pop()!)}</button>`,
      ...frames.map((f, i) => `<button data-i="${i}">${escape(frameName(f))}</button>`)];
    const html = parts.join("<i>/</i>");
    if (nav.innerHTML !== html) {
      nav.innerHTML = html;
      nav.querySelectorAll("button").forEach((b) => b.addEventListener("click", () => {
        const i = Number(b.dataset.i);
        this.fly(i < 0 ? this.layout.bounds : frames[i], false);
      }));
    }
  }

  /** The card next to the cursor: which weight, its head or neuron, its value. */
  hover(view: View, px: number, py: number, hit: Hit | null): void {
    const card = $("#card");
    if (!hit) { card.hidden = true; return; }
    const { placed: p, row, col } = hit;
    const path = this.framesAt(...centre(p, hit)).filter((f) => f.kind !== "stack").map(frameName);
    const cell = cellRect(p, hit.piece, row, col);
    const fine = Math.min(cell[2], cell[3]) * view.s >= 3; // single weights are distinguishable
    const g = p.groups, gi = g ? Math.floor((g.axis === 0 ? row : col) / g.size) : -1;
    const value = fine ? this.tiles.value(p.tensor, row, col) : undefined;
    card.innerHTML = `
      <div class="path">${path.map(escape).join("<i>/</i>")}</div>
      ${fine ? `<div class="idx">${p.rows === 1 ? `[${col}]` : `[${row}, ${col}]`}${g ? `<span>${g.label} ${gi}</span>` : ""}</div>` :
        `<div class="idx">${p.rows === 1 ? p.cols : `${p.rows} × ${p.cols}`}<span>${compact(p.rows * p.cols)}</span></div>`}
      ${fine ? `<div class="val">${value === undefined ? "…" : formatValue(value)}</div>` : ""}`;
    card.hidden = false;
    const r = card.getBoundingClientRect();
    card.style.left = `${Math.min(px + 16, view.width - r.width - 8)}px`;
    card.style.top = `${Math.min(py + 16, view.height - r.height - 8)}px`;
    if (fine && value === undefined) this.fetchValue(p.tensor, row, col);
  }

  private fetchValue(tensor: string, row: number, col: number): void {
    const id = ++this.pending;
    setTimeout(async () => {
      if (id !== this.pending) return;
      const r = await fetch(`/api/value?t=${encodeURIComponent(tensor)}&i=${row}&j=${col}`);
      if (r.status !== 200 || id !== this.pending) return;
      const { value } = await r.json();
      const el = document.querySelector("#card .val");
      if (el) el.textContent = formatValue(value);
    }, 120);
  }

  async progress(): Promise<void> {
    const bar = $("#progress");
    for (;;) {
      try {
        const p = await (await fetch("/api/progress")).json();
        const done = p.bytes / p.total;
        bar.style.setProperty("--done", String(done));
        bar.title = `${compact(p.bytes)}B of ${compact(p.total)}B ready`;
        if (done >= 1) { bar.hidden = true; return; }
      } catch { /* server restarting */ }
      await new Promise((r) => setTimeout(r, 1000));
    }
  }

  /** "12", "layer 12 mlp", "3 down", "12 head 5", "embedding": find a module and fly to it. */
  search(query: string): void {
    const q = query.toLowerCase().trim();
    const nums = [...q.matchAll(/\d+/g)].map((m) => Number(m[0]));
    const words = q.replace(/\d+/g, " ").split(/\s+/).filter(Boolean).filter((w) => w !== "layer");
    const groupWord = words.find((w) => ["head", "neuron"].includes(w));
    const roles = words.filter((w) => w !== groupWord);
    let frames = this.layout.frames;
    if (nums.length && (!groupWord || nums.length > 1)) {
      const block = frames.find((f) => f.kind === "block" && f.label === String(nums[0]));
      if (block) frames = frames.filter((f) => f === block || f.node.path.startsWith(`${block.node.path}.`));
    }
    const match = (f: Frame) => roles.every((w) => labelOf(f.node).includes(w) || f.kind.includes(w) || f.node.path.toLowerCase().includes(w));
    const candidates = frames.filter(match).sort((a, b) => a.depth - b.depth);
    let target: Rect | undefined = (roles.length ? candidates.find((f) => f.kind !== "stack") : candidates[0]) ?? undefined;
    if (groupWord && target) {
      const index = nums.at(-1)!;
      const p = this.layout.placed.find((x) => x.groups?.label.startsWith(groupWord) && (x.node.path === (target as Frame).node.path || x.node.path.startsWith(`${(target as Frame).node.path}.`)));
      if (p?.groups) {
        const g = p.groups, piece = p.pieces[0];
        const [x, y] = cellRect(p, piece, g.axis === 0 ? index * g.size : 0, g.axis === 1 ? index * g.size : 0);
        const [w, h] = pieceSize(p, piece);
        const alongX = (g.axis === 0) === p.transpose;
        const span = g.size * (g.axis === 0 ? p.rowScale : p.colScale);
        target = alongX ? { x, y: piece.y, w: span, h } : { x: piece.x, y, w, h: span };
      }
    }
    if (target) this.fly(target, true);
  }
}

function centre(p: Placed, hit: Hit): [number, number] {
  const [x, y, w, h] = cellRect(p, hit.piece, hit.row, hit.col);
  return [x + w / 2, y + h / 2];
}
