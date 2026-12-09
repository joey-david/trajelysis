// The panes of the tools panel (see tools.ts): the logit lens over the whole answer, attribution of the latest
// word, head ablation, one attention head over the conversation, and the word lens. Grids are drawn in the heat
// ramp and read by hovering; lists of units fly to a unit on a click. Each pane fetches again when the answer
// moves on, only while it is open.

import { Activity, type Packed, heat, heatCss, unpack } from "./activity";
import { tool } from "./api";
import type { Answer } from "./chat";

const $ = <T extends HTMLElement>(sel: string) => document.querySelector(sel) as T;
const shown = (t: string) => JSON.stringify(t).slice(1, -1);
const escape = (s: string) => s.replace(/[&<>"]/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[ch]!);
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

type Pick = (layer: number, role: "down" | "o", index: number) => void;

/** A pane of the tools panel. `stamp` names the answer as it stands; `shown`, what was fetched for. */
export abstract class Pane {
  protected stamp = "";
  protected shown = "";
  onPick: Pick = () => {};
  constructor(protected pane: HTMLElement) {
    // Units listed in the pane fly to themselves on a click.
    pane.addEventListener("click", (e) => {
      const b = (e.target as HTMLElement).closest<HTMLButtonElement>("button[data-layer]");
      if (b) this.onPick(Number(b.dataset.layer), b.dataset.role as "down" | "o", Number(b.dataset.index));
    });
  }
  get open(): boolean { return !this.pane.hidden; }
  /** The answer moved on (or the pane opened): fetch again if open and out of date. */
  refresh(answer: Answer | null): void {
    this.stamp = answer?.event ? `${answer.pass}:${answer.tokens.length}` : "";
    if (this.open && this.stamp && this.stamp !== this.shown) { this.shown = this.stamp; this.fetch(); }
  }
  /** The model was edited: what was fetched may no longer hold. */
  forget(): void { this.shown = ""; }
  protected abstract fetch(): void;
}

/** A pane that draws a grid and names the cell under the pointer. */
abstract class GridPane extends Pane {
  protected cellAt: ((x: number, y: number) => [number, number] | null) | null = null;
  constructor(pane: HTMLElement, protected canvas: HTMLCanvasElement) {
    super(pane);
    canvas.addEventListener("pointermove", (e) => { const at = this.cellAt?.(e.clientX, e.clientY); tip(e, at ? this.describe(...at) : null); });
    canvas.addEventListener("pointerleave", (e) => tip(e, null));
    addEventListener("resize", () => { if (this.open) this.draw(); });
  }
  protected abstract draw(): void;
  protected abstract describe(row: number, col: number): string | null;
}

/** A list of heads or neurons with signed scores, warm for and cool against, each a button that flies to it. */
function units(title: string, list: { layer: number; index: number; score: number }[], role: "down" | "o"): string {
  const top = Math.max(1e-9, ...list.map((u) => Math.abs(u.score)));
  return `<div><h4>${title}</h4>${list.map((u) => {
    const k = Math.abs(u.score) / top;
    return `<button data-layer="${u.layer}" data-role="${role}" data-index="${u.index}">layer ${u.layer} ${role === "down" ? "neuron" : "head"} ${u.index}` +
      `<span>${u.score > 0 ? "+" : ""}${u.score.toPrecision(3)}</span><i style="width:${(100 * k).toFixed(0)}%;background:${u.score >= 0 ? "var(--warm)" : "var(--cool)"}"></i></button>`;
  }).join("")}</div>`;
}

async function failed(r: Response): Promise<string> {
  try { return (await r.json()).detail ?? r.statusText; } catch { return r.statusText; }
}

// ---------- logit lens ----------

interface LogitLens { rows: string[]; columns: { reads: string; made: string }[]; cells: ([string, number, number] | null)[][] }

/** Every layer of every pass read through the unembedding: a grid coloured by how sure each point was of the word
 *  the pass chose, and for one column (the latest, or one clicked) the top guess at each layer. */
export class LogitLensPane extends GridPane {
  private data: LogitLens | null = null;
  private col = -1; // the column read out; -1 follows the latest

  constructor() {
    super($("#lens-pane"), $<HTMLCanvasElement>("#logit-grid"));
    this.canvas.addEventListener("click", (e) => { const at = this.cellAt?.(e.clientX, e.clientY); if (at) { this.col = at[1]; this.draw(); } });
  }

  protected async fetch(): Promise<void> {
    try {
      this.data = await tool<LogitLens>("logit_lens");
      $("#lens-note").classList.remove("error");
    } catch (err) {
      this.data = null;
      $("#lens-note").textContent = (err as Error).message.replace(/^logit_lens: \w+: /, "");
      $("#lens-note").classList.add("error");
    }
    this.draw();
  }

  protected draw(): void {
    const d = this.data;
    this.canvas.hidden = !d;
    if (!d) { $("#lens-column").innerHTML = ""; return; }
    const rows = d.rows.length, cols = d.columns.length, col = this.col >= 0 && this.col < cols ? this.col : cols - 1;
    this.canvas.style.height = `${Math.min(rows * 9, 300)}px`;
    // The last layer at the top; a square root spreads the small chances apart.
    this.cellAt = drawGrid(this.canvas, rows, cols, (r, c) => { const v = d.cells[rows - 1 - r][c]; return v ? Math.sqrt(v[2]) : null; });
    const g = this.canvas.getContext("2d")!, w = this.canvas.width / cols;
    g.strokeStyle = "rgba(255,255,255,0.85)";
    g.lineWidth = Math.min(2, devicePixelRatio);
    g.strokeRect(col * w + 0.5, 0.5, w - 1, this.canvas.height - 1);
    const c = d.columns[col];
    $("#lens-column").innerHTML = `<li class="head">After “${escape(shown(c.reads))}”, made <b>“${escape(shown(c.made))}”</b></li>` +
      d.rows.map((name, r) => [name, d.cells[r][col]] as const).reverse().map(([name, v]) => v
        ? `<li class="${v[0] === c.made ? "hit" : ""}"><span>${escape(name)}</span><b>“${escape(shown(v[0]))}”</b><em>${pct(v[1])}</em><i style="width:${(100 * v[1]).toFixed(0)}%;background:${heatCss(Math.sqrt(v[2]))}"></i></li>` : "").join("");
  }

  protected describe(r: number, c: number): string | null {
    const d = this.data;
    if (!d) return null;
    const row = d.rows.length - 1 - r, v = d.cells[row][c], col = d.columns[c];
    if (!v) return null;
    return `${d.rows[row]}, after “${shown(col.reads)}”\ntop guess “${shown(v[0])}” ${pct(v[1])}\n“${shown(col.made)}” (finally made) ${pct(v[2])}`;
  }
}

// ---------- attribution ----------

interface Attribution {
  chosen: string; rival: string; margin: number; explained: number; embedding: number;
  layers: { layer: number; attention: number | null; mlp: number | null }[];
  heads: { layer: number; head: number; score: number }[]; neurons: { layer: number; neuron: number; score: number }[];
  map: { neurons: Record<string, Packed>; heads: Record<string, Packed> };
}

/** Direct logit attribution of the latest word: each layer's attention and MLP as bars either side of zero, then
 *  the heads and neurons that wrote most for or against it. Their sizes light the map. */
export class AttributionPane extends Pane {
  readonly activity = new Activity();
  data: Attribution | null = null;
  onData: () => void = () => {};

  constructor() { super($("#attribution-pane")); }

  protected async fetch(): Promise<void> {
    const r = await fetch("/api/attribution"), note = $("#attribution-note");
    note.classList.toggle("error", !r.ok);
    if (!r.ok) { this.data = null; note.textContent = await failed(r); $("#attribution-layers").innerHTML = $("#attribution-lists").innerHTML = ""; this.onData(); return; }
    const d: Attribution = this.data = await r.json();
    const sizes = (rec: Record<string, Packed>) => new Map(Object.entries(rec).map(([l, p]) => [Number(l), unpack(p).map(Math.abs)]));
    this.activity.setUnits(sizes(d.map.neurons), sizes(d.map.heads), [0.95, 0.5]);
    note.innerHTML = `Why <b>“${escape(shown(d.chosen))}”</b> and not <b>“${escape(shown(d.rival))}”</b>: a margin of ${d.margin.toFixed(2)} in logits. ` +
      `Each part's share, read straight through the unembedding; together ${d.explained.toFixed(2)}. Warm pushed for it, cool against.`;
    const top = Math.max(1e-9, Math.abs(d.embedding), ...d.layers.flatMap((l) => [Math.abs(l.attention ?? 0), Math.abs(l.mlp ?? 0)]));
    const bar = (v: number | null) => v === null ? "<span></span>" : `<span title="${v.toFixed(3)}"><i style="${v >= 0 ? "left:50%" : `right:50%`};width:${(50 * Math.abs(v) / top).toFixed(1)}%;background:${v >= 0 ? "var(--warm)" : "var(--cool)"}"></i></span>`;
    $("#attribution-layers").innerHTML = `<b></b><b>Attention</b><b>MLP</b><em>embedding</em>${bar(d.embedding)}<span></span>` +
      d.layers.map((l) => `<em>${l.layer}</em>${bar(l.attention)}${bar(l.mlp)}`).join("");
    $("#attribution-lists").innerHTML = units("Heads", d.heads.map((u) => ({ layer: u.layer, index: u.head, score: u.score })), "o") +
      units("Neurons", d.neurons.map((u) => ({ layer: u.layer, index: u.neuron, score: u.score })), "down");
    this.onData();
  }
}

// ---------- head ablation ----------

interface Ablation { chosen: string; rival: string; margin: number | null; effect: (number | null)[][]; top: { layer: number; head: number; drop: number }[] }

/** Each head silenced in turn and the latest pass run again: a grid of how much the margin fell without it (layers
 *  up, heads across), and the heads that mattered most. The heads that helped light the map. */
export class AblationPane extends GridPane {
  readonly activity = new Activity();
  data: Ablation | null = null;
  onData: () => void = () => {};

  constructor() { super($("#ablation-pane"), $<HTMLCanvasElement>("#ablation-grid")); }

  protected async fetch(): Promise<void> {
    const note = $("#ablation-note"), asked = this.shown;
    note.classList.remove("error");
    note.textContent = "Silencing each head in turn…";
    let d: Ablation;
    try { d = await tool<Ablation>("head_ablation"); } catch (err) {
      this.data = null;
      note.textContent = (err as Error).message.replace(/^head_ablation: \w+: /, "");
      note.classList.add("error");
      this.draw();
      this.onData();
      return;
    }
    if (asked !== this.shown) return; // the answer moved on meanwhile
    this.data = d;
    this.activity.setUnits(new Map(), new Map(d.effect.map((row, l) => [l, Float32Array.from(row, (v) => Math.max(0, v ?? 0))])), [0.9, 0.5]);
    note.innerHTML = `Each head silenced in turn, the latest pass run again. Brighter: the model was that much less sure of <b>“${escape(shown(d.chosen))}”</b> over <b>“${escape(shown(d.rival))}”</b> without it (margin ${d.margin?.toFixed(2)}). Last layer at the top.`;
    $("#ablation-lists").innerHTML = units("Heads that mattered most", d.top.map((u) => ({ layer: u.layer, index: u.head, score: u.drop })), "o");
    this.draw();
    this.onData();
  }

  protected draw(): void {
    const d = this.data;
    this.canvas.hidden = !d;
    if (!d) { $("#ablation-lists").innerHTML = ""; return; }
    const rows = d.effect.length, cols = d.effect[0]?.length ?? 0;
    const top = Math.max(1e-9, ...d.effect.flat().map((v) => v ?? 0));
    this.canvas.style.height = `${Math.min(rows * 9, 300)}px`;
    this.cellAt = drawGrid(this.canvas, rows, cols, (r, c) => { const v = d.effect[rows - 1 - r][c]; return v === null ? null : Math.sqrt(Math.max(0, v) / top); });
  }

  protected describe(r: number, c: number): string | null {
    const d = this.data, layer = d ? d.effect.length - 1 - r : 0, v = d?.effect[layer][c];
    if (v === null || v === undefined) return null;
    return `layer ${layer} head ${c}\nwithout it the margin ${v >= 0 ? "falls" : "rises"} by ${Math.abs(v).toFixed(3)}`;
  }
}

interface Pattern { layer: number; head: number; offset: number; tokens: string[]; weights: Packed }

export class AttentionPane extends GridPane {
  private layer = $<HTMLInputElement>("#attention-layer");
  private head = $<HTMLInputElement>("#attention-head");
  private follows = true; // the pass's layer and head pick what is shown, until the inputs are changed by hand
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
    this.stamp = answer?.event ? String(answer.tokens.length) : "";
    if (this.open) this.fetch();
  }

  protected async fetch(): Promise<void> {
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

/** The word lens, in the Word tab under the lookup: it shares the tab's word box. */
export class LensPane extends GridPane {
  private input = $<HTMLInputElement>("#word");
  private data: Lens | null = null;

  constructor() {
    super($("#word-pane"), $<HTMLCanvasElement>("#lens-grid"));
    $("#word-form").addEventListener("submit", () => this.fetch());
  }

  refresh(answer: Answer | null): void {
    this.stamp = answer?.event ? `${answer.pass}:${answer.tokens.length}` : "";
    if (this.open) this.fetch();
  }

  protected async fetch(): Promise<void> {
    const word = this.input.value.trim(), key = `${word}|${this.stamp}`;
    if (!word || !this.stamp || key === this.shown) return;
    this.shown = key;
    const r = await fetch(`/api/wordlens?text=${encodeURIComponent(word)}`);
    if (this.shown !== key) return;
    this.canvas.hidden = !r.ok;
    this.data = r.ok ? await r.json() : null;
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
