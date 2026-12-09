// The few controls around the map: where you are, what is under the cursor, and whether tiles are still on their way.

import { type Activity, heatCss } from "./activity";
import { framesAt } from "./aim";
import { type Frame, type Layout } from "./layout";
import { cellRect, formatValue } from "./overlay";
import { Glass } from "./glass";
import type { Pick } from "./space";
import type { Tiles } from "./tiles";
import type { Structure } from "./types";

const $ = <T extends HTMLElement>(sel: string) => document.querySelector(sel) as T;
const escape = (s: string) => s.replace(/[&<>"]/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[ch]!);
const compact = (n: number) => (n >= 1e9 ? `${(n / 1e9).toFixed(2)}B` : n >= 1e6 ? `${(n / 1e6).toFixed(1)}M` : n >= 1e3 ? `${(n / 1e3).toFixed(1)}k` : `${n}`);

const frameName = (f: Frame) => (f.kind === "block" ? `layer ${f.label}` : f.label);

export class Ui {
  private pending = 0;
  activity: Activity | null = null; // what lights the map, for the card's readout

  constructor(private s: Structure, private layout: Layout, private tiles: Tiles) {
    const m = s.model;
    $("#model").innerHTML = `<b>${escape(m.ref)}</b><span>${compact(m.params)} weights</span>`;
  }

  /** The card next to the cursor: which weight, its head or neuron, its value. */
  hover(width: number, height: number, px: number, py: number, hit: Pick | null): void {
    const card = $("#card");
    if (!hit) { card.hidden = true; return; }
    const { placed: p, row, col } = hit;
    const cell = cellRect(p, hit.piece, row, col);
    const path = framesAt(this.layout, cell[0] + cell[2] / 2, cell[1] + cell[3] / 2).map(frameName);
    const fine = Math.min(cell[2], cell[3]) * hit.scale >= 3; // single weights are distinguishable
    const g = p.groups, gi = g ? Math.floor((g.axis === 0 ? row : col) / g.size) : -1;
    const value = fine ? this.tiles.value(p.tensor, row, col) : undefined;
    card.innerHTML = `
      <div class="path">${path.map(escape).join("<i>/</i>")}</div>
      ${fine ? `<div class="idx">${p.rows === 1 ? `[${col}]` : `[${row}, ${col}]`}${g ? `<span>${g.label} ${gi}</span>` : ""}</div>` :
        `<div class="idx">${g ? `${g.label} ${gi}` : p.rows === 1 ? p.cols : `${p.rows} × ${p.cols}`}<span>${g ? `of ${g.count}` : compact(p.rows * p.cols)}</span></div>`}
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

  /** Connect an agent: a card, grown out of the button that opened it, with the prompt to paste into Claude
   *  Code, Codex or agy and a button that copies it. The prompt points the agent at this page's guide. */
  operate(): void {
    const card = $("#agent"), prompt = $("#agent-prompt"), copy = $<HTMLButtonElement>("#agent-copy"), label = copy.querySelector("span")!;
    prompt.textContent = `Loupe is running at ${location.origin} with ${this.s.model.ref} open, and I'm watching it in my browser. ` +
      `Read ${location.origin}/agent.md with curl and follow it to inspect and edit the model through Loupe's HTTP API. ` +
      `Then tell me you're connected and wait for my request.`;
    // The card grows out of the button that opened it: beside the tools rail, or over the conversation's menu.
    let from: HTMLElement = $("#tools");
    const glass = new Glass(card, () => from, () => true, false);
    document.querySelectorAll<HTMLButtonElement>("[data-operate]").forEach((b) => b.addEventListener("click", () => {
      const inRail = !!b.closest("#tools");
      from = inRail ? b : $("#chat-options");
      const r = from.getBoundingClientRect();
      card.style.left = inRail ? `${$("#tools").getBoundingClientRect().right + 12}px` : "auto";
      card.style.right = inRail ? "auto" : `${Math.max(12, innerWidth - r.right)}px`;
      card.style.top = inRail ? "auto" : `${r.top}px`;
      card.style.bottom = inRail ? `${Math.max(12, innerHeight - r.bottom)}px` : "auto";
      glass.show(!glass.shown);
    }));
    copy.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(prompt.textContent ?? "");
        label.textContent = "Copied";
        copy.classList.add("done");
      } catch {
        label.textContent = "Select the text and copy it";
      }
      setTimeout(() => { label.textContent = "Copy prompt"; copy.classList.remove("done"); }, 2000);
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
}
