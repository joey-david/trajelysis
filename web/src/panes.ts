// The conversation sheet's other tabs: one attention head over the whole conversation, and the word lens (the
// chance of a word at every layer of every token of the answer). Both are grids drawn in the heat ramp, read by
// hovering.

import { type Packed, heat, unpack } from "./activity";
import type { Answer } from "./chat";

const $ = <T extends HTMLElement>(sel: string) => document.querySelector(sel) as T;
const shown = (t: string) => JSON.stringify(t).slice(1, -1);
const pct = (p: number) => (p >= 0.995 ? "100%" : p >= 0.1 ? `${Math.round(p * 100)}%` : p >= 0.001 ? `${(p * 100).toFixed(1)}%` : "<0.1%");

/** Draw a grid of values in 0..1 (null: empty) filling a canvas; returns the cell under a point, for hovering. */
function drawGrid(c: HTMLCanvasElement, rows: number, cols: number, at: (r: number, c: number) => number | null): (x: number, y: number) => [number, number] | null {
  const dpr = Math.min(devicePixelRatio, 2), W = c.clientWidth, H = c.clientHeight;
  c.width = Math.round(W * dpr); c.height = Math.round(H * dpr);
  const img = new ImageData(cols, rows);
  for (let r = 0; r < rows; r++) for (let k = 0; k < cols; k++) {
    const v = at(r, k), o = (r * cols + k) * 4;
    if (v === null) continue;
    const [R, G, B] = heat(v), a = Math.min(1, v * 4); // weak cells fade into the ground
    img.data.set([16 + (R - 16) * a, 18 + (G - 18) * a, 22 + (B - 22) * a, 255], o);
  }
  const tmp = document.createElement("canvas");
  tmp.width = cols; tmp.height = rows;
  tmp.getContext("2d")!.putImageData(img, 0, 0);
  const g = c.getContext("2d")!;
  g.clearRect(0, 0, c.width, c.height);
  g.imageSmoothingEnabled = false;
  g.drawImage(tmp, 0, 0, c.width, c.height);
  return (x, y) => {
    const r = c.getBoundingClientRect(), row = Math.floor(((y - r.top) / r.height) * rows), col = Math.floor(((x - r.left) / r.width) * cols);
    return row >= 0 && row < rows && col >= 0 && col < cols ? [row, col] : null;
  };
}

function tip(e: PointerEvent, text: string | null): void {
  const t = $("#tip");
  t.hidden = !text;
  if (!text) return;
  t.textContent = text;
  const r = t.getBoundingClientRect();
  t.style.left = `${Math.min(e.clientX + 14, innerWidth - r.width - 8)}px`;
  t.style.top = `${e.clientY + 14}px`;
}

/** A pane that draws a grid and names the cell under the pointer. */
abstract class GridPane {
  protected cellAt: ((x: number, y: number) => [number, number] | null) | null = null;
  constructor(protected pane: HTMLElement, protected canvas: HTMLCanvasElement) {
    canvas.addEventListener("pointermove", (e) => { const at = this.cellAt?.(e.clientX, e.clientY); tip(e, at ? this.describe(...at) : null); });
    canvas.addEventListener("pointerleave", (e) => tip(e, null));
    addEventListener("resize", () => { if (this.open) this.draw(); });
  }
  get open(): boolean { return !this.pane.hidden; }
  protected abstract draw(): void;
  protected abstract describe(row: number, col: number): string | null;
}

interface Pattern { layer: number; head: number; offset: number; tokens: string[]; weights: Packed }

export class AttentionPane extends GridPane {
  private layer = $<HTMLInputElement>("#attention-layer");
  private head = $<HTMLInputElement>("#attention-head");
  private follows = true; // the pass's layer and head pick what is shown, until the inputs are changed by hand
  private stamp = ""; // the conversation's length: it grew, so the pattern is fetched again
  private shown = ""; // what was fetched last: layer, head and stamp
  private data: { p: Pattern; w: Float32Array } | null = null;

  constructor(private layers: number, private heads: number) {
    super($("#attention-pane"), $<HTMLCanvasElement>("#attention-grid"));
    this.layer.max = String(layers - 1);
    this.head.max = String(heads - 1);
    for (const input of [this.layer, this.head]) {
      input.addEventListener("change", () => { this.follows = false; $("#attention-note").textContent = "picked by hand"; this.fetch(); });
      input.addEventListener("keydown", (e) => e.stopPropagation());
    }
  }

  /** The pass is at this layer, with this head picked: show it, while following. */
  follow(layer: number | null, head: number): void {
    if (!this.follows || layer === null) return;
    this.layer.value = String(layer);
    this.head.value = String(Math.max(0, head));
  }

  /** Point the pane at a head (a click on one), and follow the pass again. */
  pick(layer: number, head: number): void {
    this.follows = true;
    $("#attention-note").textContent = "follows the pass";
    this.follow(layer, head);
  }

  /** Fetch again if the conversation grew or the head changed since the last fetch. */
  refresh(answer: Answer | null): void {
    this.stamp = answer ? String(answer.tokens.length) : "";
    if (this.open && answer) this.fetch();
  }

  private async fetch(): Promise<void> {
    const layer = Math.min(this.layers - 1, Math.max(0, Number(this.layer.value))), head = Math.min(this.heads - 1, Math.max(0, Number(this.head.value)));
    const key = `${layer}:${head}:${this.stamp}`;
    if (!this.stamp || key === this.shown) return;
    this.shown = key;
    const r = await fetch(`/api/attention?layer=${layer}&head=${head}`);
    if (!r.ok || this.shown !== key) return;
    const p: Pattern = await r.json();
    this.data = { p, w: unpack(p.weights) };
    this.draw();
  }

  protected draw(): void {
    if (!this.data) return;
    const n = this.data.p.tokens.length, w = this.data.w;
    this.canvas.style.aspectRatio = "1";
    this.cellAt = drawGrid(this.canvas, n, n, (r, c) => (c > r ? null : Math.sqrt(w[r * n + c])));
  }

  protected describe(r: number, c: number): string | null {
    const d = this.data;
    if (!d || c > r) return null;
    const t = d.p.tokens, n = t.length;
    return `layer ${d.p.layer} head ${d.p.head}\n“${shown(t[r])}” reads “${shown(t[c])}”  ${pct(d.w[r * n + c])}`;
  }
}

interface Lens { tokens: string[]; rows: string[]; columns: { reads: string; made: string }[]; p: (number | null)[][] }

export class LensPane extends GridPane {
  private input = $<HTMLInputElement>("#lens-word");
  private data: Lens | null = null;
  private stamp = ""; // the answer's pass and length: it moved on, so the lens is fetched again
  private shown = ""; // what was fetched last: word and stamp

  constructor() {
    super($("#lens-pane"), $<HTMLCanvasElement>("#lens-grid"));
    $("#lens-form").addEventListener("submit", (e) => { e.preventDefault(); this.fetch(); });
    this.input.addEventListener("keydown", (e) => e.stopPropagation());
  }

  /** A word to look at, e.g. from the lookup box, if none is set. */
  suggest(word: string): void { if (!this.input.value) this.input.value = word; }

  refresh(answer: Answer | null): void {
    this.stamp = answer ? `${answer.pass}:${answer.tokens.length}` : "";
    if (this.open && answer) this.fetch();
  }

  private async fetch(): Promise<void> {
    const word = this.input.value.trim(), key = `${word}|${this.stamp}`;
    if (!word || !this.stamp || key === this.shown) return;
    this.shown = key;
    const r = await fetch(`/api/wordlens?text=${encodeURIComponent(word)}`);
    if (this.shown !== key) return;
    if (!r.ok) { this.data = null; this.canvas.getContext("2d")!.clearRect(0, 0, this.canvas.width, this.canvas.height); return; }
    this.data = await r.json();
    this.draw();
  }

  protected draw(): void {
    const d = this.data;
    if (!d) return;
    const rows = d.rows.length, cols = d.columns.length;
    this.canvas.style.aspectRatio = "";
    // Embedding at the bottom, the last layer at the top; a square root spreads the small chances apart.
    this.cellAt = drawGrid(this.canvas, rows, cols, (r, c) => { const v = d.p[rows - 1 - r][c]; return v === null ? null : Math.sqrt(v); });
  }

  protected describe(r: number, c: number): string | null {
    const d = this.data;
    if (!d) return null;
    const v = d.p[d.rows.length - 1 - r][c], col = d.columns[c];
    if (v === null) return null;
    return `${d.rows[d.rows.length - 1 - r]}, token ${c + 1}: after “${shown(col.reads)}”, made “${shown(col.made)}”\nchance of ${d.tokens.map((t) => `“${shown(t)}”`).join(" or ")}  ${pct(v)}`;
  }
}
