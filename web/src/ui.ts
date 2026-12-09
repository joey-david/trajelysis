// The few controls around the map: where you are, what is under the cursor, search, and whether tiles are still on their way.

import { type Activity, heatCss } from "./activity";
import { type Frame, type Layout, labelOf, pieceSize } from "./layout";
import { cellRect, formatValue } from "./overlay";
import type { Pick, Space } from "./space";
import type { Tiles } from "./tiles";
import type { Structure } from "./types";
import type { Rect } from "./view";

const $ = <T extends HTMLElement>(sel: string) => document.querySelector(sel) as T;
const escape = (s: string) => s.replace(/[&<>"]/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[ch]!);
const compact = (n: number) => (n >= 1e9 ? `${(n / 1e9).toFixed(2)}B` : n >= 1e6 ? `${(n / 1e6).toFixed(1)}M` : n >= 1e3 ? `${(n / 1e3).toFixed(1)}k` : `${n}`);

const frameName = (f: Frame) => (f.kind === "block" ? `layer ${f.label}` : f.label);

export class Ui {
  private fly: (r: Rect, g: number, select: boolean) => void = () => {};
  private pending = 0;
  activity: Activity | null = null; // what lights the map, for the card's readout

  constructor(private s: Structure, private layout: Layout, private tiles: Tiles) {
    const m = s.model;
    $("#model").innerHTML = `<b>${escape(m.ref)}</b><span>${compact(m.params)} weights</span>`;
  }

  onFly(f: (r: Rect, g: number, select: boolean) => void): void { this.fly = f; }

  /** The frames containing a map point, outermost first. */
  framesAt(x: number, y: number): Frame[] {
    return this.layout.frames.filter((f) => x >= f.x && x < f.x + f.w && y >= f.y && y < f.y + f.h)
      .sort((a, b) => a.depth - b.depth || b.w * b.h - a.w * a.h);
  }

  /** The breadcrumb of what surrounds the centre of the screen; each part flies to that module. */
  crumbs(space: Space): void {
    // Only modules that fill much of the screen: the ones you are inside.
    const { x, y, scale } = space.focus();
    const frames = this.framesAt(x, y).filter((f) => (f.w * scale > 0.5 * space.width || f.h * scale > 0.5 * space.height));
    const nav = $("#crumbs");
    // The model is named beside the breadcrumb already, so its root is a "whole model" button.
    const parts = [`<button data-i="-1" class="home" title="Whole model (0)"><svg viewBox="0 0 16 16"><rect x="2.5" y="2.5" width="4.5" height="4.5" rx="1"/><rect x="9" y="2.5" width="4.5" height="4.5" rx="1"/><rect x="2.5" y="9" width="4.5" height="4.5" rx="1"/><rect x="9" y="9" width="4.5" height="4.5" rx="1"/></svg></button>`,
      ...frames.map((f, i) => `<button data-i="${i}">${escape(frameName(f))}</button>`)];
    const html = parts.join("<i>/</i>");
    if (nav.innerHTML !== html) {
      nav.innerHTML = html;
      nav.querySelectorAll("button").forEach((b) => b.addEventListener("click", () => {
        const i = Number(b.dataset.i);
        if (i < 0) this.fly(this.layout.bounds, -1, false);
        else this.fly(frames[i], frames[i].group, false);
      }));
    }
  }

  /** The card next to the cursor: which weight, its head or neuron, its value. */
  hover(width: number, height: number, px: number, py: number, hit: Pick | null): void {
    const card = $("#card");
    if (!hit) { card.hidden = true; return; }
    const { placed: p, row, col } = hit;
    const cell = cellRect(p, hit.piece, row, col);
    const path = this.framesAt(cell[0] + cell[2] / 2, cell[1] + cell[3] / 2).filter((f) => f.kind !== "stack").map(frameName);
    const fine = Math.min(cell[2], cell[3]) * hit.scale >= 3; // single weights are distinguishable
    const g = p.groups, gi = g ? Math.floor((g.axis === 0 ? row : col) / g.size) : -1;
    const value = fine ? this.tiles.value(p.tensor, row, col) : undefined;
    card.innerHTML = `
      <div class="path">${path.map(escape).join("<i>/</i>")}</div>
      ${fine ? `<div class="idx">${p.rows === 1 ? `[${col}]` : `[${row}, ${col}]`}${g ? `<span>${g.label} ${gi}</span>` : ""}</div>` :
        `<div class="idx">${p.rows === 1 ? p.cols : `${p.rows} × ${p.cols}`}<span>${compact(p.rows * p.cols)}</span></div>`}
      ${fine ? `<div class="val">${value === undefined ? "…" : formatValue(value)}</div>` : ""}`;
    const about = g && this.activity?.about(p, gi);
    if (about) {
      const nth = (n: number) => `${n}${n % 100 >= 11 && n % 100 <= 13 ? "th" : ["th", "st", "nd", "rd"][n % 10] ?? "th"}`;
      card.insertAdjacentHTML("beforeend", `<div class="act"><i style="background:${heatCss(about.t)}"></i>${about.unit} ${gi} ${about.unit === "head" ? "wrote" : "fired"} ${formatValue(about.value)}<span>${about.rank === 1 ? "strongest" : `${nth(about.rank)} strongest`} of ${about.count}</span></div>`);
    }
    card.hidden = false;
    const r = card.getBoundingClientRect();
    card.style.left = `${Math.min(px + 16, width - r.width - 8)}px`;
    card.style.top = `${Math.min(py + 16, height - r.height - 8)}px`;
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

  /** The button that copies a prompt for Claude Code, Codex or agy: where Loupe is and where its guide is. */
  operate(): void {
    const button = $<HTMLButtonElement>("#operate"), text = button.querySelector("span")!, label = text.textContent;
    const prompt = () => `Loupe is running at ${location.origin} with ${this.s.model.ref} open, and I'm watching it in my browser. ` +
      `Read ${location.origin}/agent.md with curl and follow it to inspect and edit the model through Loupe's HTTP API. ` +
      `Then tell me you're connected and wait for my request.`;
    button.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(prompt());
        text.textContent = "Copied: paste it into your agent";
      } catch {
        text.textContent = "Could not copy";
      }
      setTimeout(() => { text.textContent = label; }, 2000);
    });
  }

  /** A moving line along the bottom while the server is still reading or making tiles. */
  async progress(): Promise<void> {
    const bar = $("#progress");
    for (;;) {
      try {
        const p = await (await fetch("/api/progress")).json();
        bar.classList.toggle("on", p.jobs + p.reads > 0);
        bar.title = `${p.jobs} tiles waiting, ${p.reads} reads in flight`;
      } catch { /* server restarting */ }
      await new Promise((r) => setTimeout(r, 500));
    }
  }

  /** "12", "layer 12 mlp", "3 down", "12 head 5", "3 expert 7", "embedding": find a module and fly to it. */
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
    const expert = words.includes("expert") && nums.length > 1 ? `expert ${nums[1]}` : null;
    const match = (f: Frame) => expert ? labelOf(f.node) === expert : roles.every((w) => labelOf(f.node).includes(w) || f.kind.includes(w) || f.node.path.toLowerCase().includes(w));
    const candidates = frames.filter(match).sort((a, b) => a.depth - b.depth);
    const frame = (roles.length ? candidates.find((f) => f.kind !== "stack") : candidates[0]) ?? undefined;
    let target: Rect | undefined = frame;
    if (groupWord && frame) {
      const index = nums.at(-1)!;
      const p = this.layout.placed.find((x) => x.groups?.label.startsWith(groupWord) && (x.node.path === frame.node.path || x.node.path.startsWith(`${frame.node.path}.`)));
      if (p?.groups) {
        const g = p.groups, piece = p.pieces[0];
        const [x, y] = cellRect(p, piece, g.axis === 0 ? index * g.size : 0, g.axis === 1 ? index * g.size : 0);
        const [w, h] = pieceSize(p, piece);
        const alongX = (g.axis === 0) === p.transpose;
        const span = g.size * (g.axis === 0 ? p.rowScale : p.colScale);
        target = alongX ? { x, y: piece.y, w: span, h } : { x: piece.x, y, w, h: span };
      }
    }
    if (target && frame) this.fly(target, frame.group, true);
  }
}
