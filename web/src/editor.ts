// Edit by clicking: a card grown out of the clicked spot that changes what was clicked (one weight, an input or
// output line of weights, a head or neuron, the whole matrix) and can widen to the others. The value is typed,
// picked from a few presets, or dragged: on the number in the card, or on the weight itself on the map. Every
// change goes through the tool API, so it lands in the edit history and undoes like an agent's.

import type { Aim } from "./aim";
import { tool } from "./api";
import { Glass } from "./glass";
import type { Placed } from "./layout";
import { formatValue } from "./overlay";
import { layerOf } from "./targets";
import type { Tiles } from "./tiles";

const $ = <T extends HTMLElement>(sel: string) => document.querySelector(sel) as T;
const escape = (s: string) => s.replace(/[&<>"]/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[ch]!);

type Scope = "weight" | "row" | "col" | "unit" | "matrix"; // row and col: the tensor's, as stored
type Op = "set" | "scale" | "add" | "clamp";
const PRESETS: Record<Op, number[]> = { set: [0], scale: [0, 0.5, 2, -1], add: [], clamp: [0] };

/** Where a matrix sits in the model, for titles: "layer 4 · q". */
const place = (p: Placed) => {
  const layer = layerOf(p.node.path), role = p.node.role ?? p.label;
  return layer >= 0 ? `layer ${layer} · ${role}` : p.label;
};

export class Editor {
  private card = $("#editor");
  private glass: Glass;
  private spot = document.createElement("div"); // the clicked point, for the card to grow out of
  private aim: Extract<Aim, { p: Placed }> | null = null; // what was clicked
  private scope: Scope = "weight";
  private op: Op = "set";
  private value = 0;
  private start = 0; // the weight's value when clicked
  private scrub: { x: number; y: number; v: number; step: number } | null = null;
  /** The aim the card acts on, to outline on the map. */
  get target(): Aim | null { return this.glass.shown && this.aim ? this.widened() : null; }

  constructor(private tiles: Tiles) {
    this.spot.className = "spot";
    document.body.append(this.spot);
    this.glass = new Glass(this.card, () => this.spot, (e) => (e.target as HTMLElement).id !== "gl"); // on the map, a drag pans and a click decides
    this.card.addEventListener("click", (e) => this.click(e));
    this.card.addEventListener("keydown", (e) => {
      e.stopPropagation(); // typing is not a map shortcut
      if (e.key === "Enter") this.apply();
    });
    this.card.addEventListener("input", (e) => {
      const v = Number((e.target as HTMLInputElement).value);
      if (Number.isFinite(v)) this.value = v;
    });
    this.card.addEventListener("pointerdown", (e) => {
      if ((e.target as HTMLElement).closest(".value") && !(e.target instanceof HTMLInputElement && document.activeElement === e.target)) this.grab(e);
    });
    addEventListener("pointermove", (e) => this.drag(e));
    addEventListener("pointerup", () => this.release());
    addEventListener("keydown", (e) => { // ⌘Z undoes the latest edit, from here or an agent
      const typing = e.target instanceof HTMLTextAreaElement || (e.target instanceof HTMLInputElement && !this.card.contains(e.target)); // the card's number has no undo of its own worth keeping
      if ((e.metaKey || e.ctrlKey) && e.key === "z" && !typing) { e.preventDefault(); e.stopPropagation(); this.undo(); }
    }, true); // before the card keeps its keys to itself
  }

  get shown(): boolean { return this.glass.shown; }
  hide(): void { this.glass.show(false); }

  /** Open on what was clicked, at the click. */
  open(aim: Extract<Aim, { p: Placed }>, x: number, y: number): void {
    this.aim = aim;
    this.scope = aim.kind === "line" ? (aim.axis === 0 ? "row" : "col") : aim.kind;
    this.op = this.scope === "weight" ? "set" : "scale";
    this.start = aim.kind === "weight" ? this.tiles.value(aim.p.tensor, aim.row, aim.col) ?? NaN : NaN;
    this.value = this.op === "set" ? this.start : 1;
    if (aim.kind === "weight" && Number.isNaN(this.start)) this.fetchValue(aim.p.tensor, aim.row, aim.col);
    Object.assign(this.spot.style, { left: `${x - 6}px`, top: `${y - 6}px` });
    // Beside the click, kept on screen.
    const w = 340, h = 260;
    this.card.style.left = `${Math.min(innerWidth - w - 12, x + 14)}px`;
    this.card.style.top = `${Math.max(64, Math.min(innerHeight - h - 12, y - 20))}px`;
    this.render();
    if (this.glass.shown) return;
    this.glass.show(true);
  }

  /** A drag that starts on the weight being edited sets its value, up for more; false if it is not that weight. */
  grabWeight(aim: Aim | null, e: PointerEvent): boolean {
    const a = this.aim;
    if (!this.glass.shown || !a || a.kind !== "weight" || this.scope !== "weight" || aim?.kind !== "weight" || aim.p !== a.p || aim.row !== a.row || aim.col !== a.col) return false;
    this.grab(e);
    return true;
  }

  private grab(e: PointerEvent): void {
    const rms = this.tiles.rms.get(this.aim!.p.tensor) ?? 0.02;
    const step = this.op === "scale" ? 0.01 : Math.max(Math.abs(this.value) || 0, rms) * 0.01; // per pixel
    this.scrub = { x: e.clientX, y: e.clientY, v: Number.isFinite(this.value) ? this.value : 0, step };
    document.body.classList.add("scrubbing");
    e.preventDefault();
  }

  private drag(e: PointerEvent): void {
    const s = this.scrub;
    if (!s) return;
    const d = (e.clientX - s.x) - (e.clientY - s.y); // right or up for more
    this.value = s.v + d * s.step * (e.shiftKey ? 0.1 : 1);
    const input = this.card.querySelector<HTMLInputElement>(".value input");
    if (input) input.value = String(+this.value.toPrecision(4));
  }

  private release(): void {
    if (!this.scrub) return;
    const moved = this.value !== this.scrub.v;
    this.scrub = null;
    document.body.classList.remove("scrubbing");
    if (moved) this.apply();
  }

  /** The aim widened to the scope chosen in the card. */
  private widened(): Aim {
    const a = this.aim!;
    if (this.scope === "matrix") return { kind: "matrix", p: a.p };
    if (a.kind !== "weight") return a;
    if (this.scope === "unit") { const g = a.p.groups!; return { kind: "unit", p: a.p, index: Math.floor((g.axis === 0 ? a.row : a.col) / g.size) }; }
    if (this.scope === "row") return { kind: "line", p: a.p, piece: a.piece, axis: 0, index: a.row };
    if (this.scope === "col") return { kind: "line", p: a.p, piece: a.piece, axis: 1, index: a.col };
    return a;
  }

  /** Names in the model's terms: a line is one output's weights or one input's. */
  private describe(t: Aim): [string, string] {
    if (t.kind === "part") return [t.frame.label, ""];
    const p = t.p, inAxis = p.node.in_axis ?? 1;
    if (t.kind === "weight") return [`Weight [${t.row}, ${t.col}]`, place(p)];
    if (t.kind === "line") return [t.axis === inAxis ? `Input ${t.index}` : `Output ${t.index}`, `${t.axis === inAxis ? "every weight reading it" : "every weight writing it"} · ${place(p)}`];
    if (t.kind === "unit") return [`${p.groups!.label[0].toUpperCase()}${p.groups!.label.slice(1)} ${t.index}`, place(p)];
    return ["Whole matrix", `${p.rows} × ${p.cols} · ${place(p)}`];
  }

  /** Neurons and query heads are edited as they run (their output scaled or clamped); all else in the weights. */
  private live(t: Aim): boolean { return t.kind === "unit" && t.p.groups!.label !== "kv head"; }

  private render(): void {
    const a = this.aim!, t = this.widened(), [title, sub] = this.describe(t), live = this.live(t);
    const ops: Op[] = live ? ["scale", "clamp"] : ["set", "scale", "add"];
    if (!ops.includes(this.op)) this.op = "scale";
    const side = (axis: number) => (axis === (a.p.node.in_axis ?? 1) ? "Input" : "Output"), g = a.p.groups;
    const unit: [Scope, string][] = g && ["neuron", "head", "kv head"].includes(g.label) ? [["unit", g.label === "kv head" ? "KV head" : `${g.label[0].toUpperCase()}${g.label.slice(1)}`]] : [];
    const scopes: [Scope, string][] = a.p.rows === 1 ? [["weight", "Weight"], ["matrix", "Vector"]] // a norm's gains
      : [["weight", "Weight"], ["row", side(0)], ["col", side(1)], ...unit, ["matrix", "Matrix"]];
    const shown = a.kind === "weight" ? scopes : scopes.filter(([s]) => s === this.scope || s === "matrix");
    const verb = { set: "Set to", scale: "Multiply by", add: "Add", clamp: "Clamp at" }[this.op];
    this.card.innerHTML = `
      <div class="head"><b>${escape(title)}</b><span class="muted">${escape(sub)}</span></div>
      ${a.kind === "weight" ? `<div class="now muted">now ${Number.isNaN(this.start) ? "…" : formatValue(this.start)}</div>` : ""}
      ${shown.length > 1 ? `<div class="seg small scopes">${shown.map(([s, l]) => `<button data-scope="${s}" class="${s === this.scope ? "on" : ""}">${l}</button>`).join("")}</div>` : ""}
      <div class="seg small ops">${ops.map((o) => `<button data-op="${o}" class="${o === this.op ? "on" : ""}">${o[0].toUpperCase()}${o.slice(1)}</button>`).join("")}</div>
      <label class="value" title="Type a value, or drag here: right or up for more, Shift for finer"><span>${verb}</span><input type="number" step="any" value="${Number.isFinite(this.value) ? +this.value.toPrecision(4) : ""}"></label>
      ${PRESETS[this.op].length ? `<div class="presets">${PRESETS[this.op].map((v) => `<button data-preset="${v}">${this.op === "scale" ? "×" : ""}${v === 0.5 ? "½" : String(v).replace("-", "−")}</button>`).join("")}</div>` : ""}
      <div class="actions"><button class="btn" data-undo title="Undo the latest edit (⌘Z)">Undo</button><button class="btn primary" data-apply>Apply<kbd>⏎</kbd></button></div>
      <p class="done muted" hidden></p>`;
  }

  private click(e: MouseEvent): void {
    const b = (e.target as HTMLElement).closest<HTMLButtonElement>("button");
    if (!b) return;
    if (b.dataset.scope) {
      const s = b.dataset.scope as Scope;
      this.scope = s;
      if (s !== "weight" && this.op === "set") { this.op = "scale"; this.value = 1; }
      this.render();
    } else if (b.dataset.op) {
      this.op = b.dataset.op as Op;
      this.value = this.op === "scale" ? 1 : this.op === "add" ? 0 : this.op === "set" && this.scope === "weight" ? this.start : 0;
      this.render();
    } else if (b.dataset.preset) { this.value = Number(b.dataset.preset); this.apply(); }
    else if ("apply" in b.dataset) this.apply();
    else if ("undo" in b.dataset) this.undo();
  }

  private async apply(): Promise<void> {
    const t = this.widened(), v = this.value;
    if (!Number.isFinite(v) || t.kind === "part") return;
    const p = t.p, layer = layerOf(p.node.path);
    try {
      if (this.live(t) && t.kind === "unit") {
        await tool(p.groups!.label === "neuron" ? "edit_neurons" : "edit_heads", { layer, [p.groups!.label === "neuron" ? "neurons" : "heads"]: [t.index], op: this.op, value: v });
      } else {
        const span = (n: number, i?: number): [number, number] => (i === undefined ? [0, n] : [i, i + 1]);
        let rows = span(p.rows), cols = span(p.cols);
        if (t.kind === "weight") { rows = span(p.rows, t.row); cols = span(p.cols, t.col); }
        if (t.kind === "line") { if (t.axis === 0) rows = span(p.rows, t.index); else cols = span(p.cols, t.index); }
        if (t.kind === "unit") { const g = p.groups!; const r: [number, number] = [t.index * g.size, (t.index + 1) * g.size]; if (g.axis === 0) rows = r; else cols = r; }
        await tool("edit_weights", { tensor: p.tensor, rows, cols, op: this.op, value: v });
      }
      if (t.kind === "weight" && this.op === "set") this.start = v;
      this.done(`${{ set: "Set to", scale: "Multiplied by", add: "Added", clamp: "Clamped at" }[this.op]} ${String(+v.toPrecision(4)).replace("-", "−")}. ⌘Z undoes it.`);
    } catch (err) { this.done((err as Error).message, true); }
  }

  private async undo(): Promise<void> {
    try {
      const undone = await tool<{ label: string }[]>("undo", {});
      this.done(undone.length ? `Undid: ${undone[0].label}` : "Nothing to undo");
      const a = this.aim;
      if (a?.kind === "weight") this.fetchValue(a.p.tensor, a.row, a.col);
    } catch (err) { this.done((err as Error).message, true); }
  }

  private done(text: string, error = false): void {
    const p = this.card.querySelector<HTMLElement>(".done");
    if (!p) return;
    p.textContent = text;
    p.classList.toggle("error", error);
    p.hidden = false;
    const now = this.card.querySelector(".now");
    if (now && Number.isFinite(this.start)) now.textContent = `now ${formatValue(this.start)}`;
  }

  private async fetchValue(tensor: string, row: number, col: number): Promise<void> {
    const r = await fetch(`/api/value?t=${encodeURIComponent(tensor)}&i=${row}&j=${col}`);
    if (!r.ok) return;
    const { value } = await r.json();
    const a = this.aim;
    if (a?.kind !== "weight" || a.row !== row || a.col !== col) return;
    this.start = value;
    if (this.op === "set" && !Number.isFinite(this.value)) this.value = value;
    const now = this.card.querySelector(".now"), input = this.card.querySelector<HTMLInputElement>(".value input");
    if (now) now.textContent = `now ${formatValue(value)}`;
    if (input && this.op === "set" && !input.value) input.value = String(+value.toPrecision(4));
  }
}
