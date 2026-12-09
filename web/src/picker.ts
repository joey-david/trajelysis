// The model picker: search the Hugging Face hub for text-generation models and open one in place of the current.

import { tool } from "./api";
import { Glass } from "./glass";

const $ = <T extends HTMLElement>(sel: string) => document.querySelector(sel) as T;
const escape = (s: string) => s.replace(/[&<>"]/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[ch]!);
const compact = (n: number) => (n >= 1e9 ? `${(n / 1e9).toFixed(1)}B` : n >= 1e6 ? `${(n / 1e6).toFixed(0)}M` : n >= 1e3 ? `${(n / 1e3).toFixed(0)}k` : `${n}`);

interface Found { id: string; downloads: number; parameters: number | null; gated: boolean }

export class Picker {
  private box = $("#picker");
  private input = $<HTMLInputElement>("#picker input");
  private list = $("#picker ul");
  private query = 0;
  private glass = new Glass(this.box, () => $("#model")); // grows out of the model's name

  constructor() {
    $("#model").addEventListener("click", () => this.toggle(true));
    this.input.addEventListener("input", () => this.search());
    this.input.addEventListener("keydown", (e) => {
      if (e.key === "Enter") this.open(this.input.value.trim());
      e.stopPropagation();
    });
  }

  toggle(on: boolean): void {
    if (on) { // over the top bar, from its left edge, so it grows out of the model's name in place
      const bar = $("#top").getBoundingClientRect();
      this.box.style.left = `${bar.left}px`;
      this.box.style.width = `${Math.max(bar.width, 440)}px`;
    }
    this.glass.show(on);
    if (on) { this.input.focus(); this.input.select(); this.search(); }
  }

  /** Search as you type, keeping only the latest answer. */
  private async search(): Promise<void> {
    const id = ++this.query;
    await new Promise((r) => setTimeout(r, 200));
    if (id !== this.query) return;
    try {
      const found = await tool<Found[]>("search_models", { query: this.input.value.trim(), limit: 15 });
      if (id !== this.query) return;
      this.list.innerHTML = found.map((m) => `<li data-id="${escape(m.id)}"><b>${escape(m.id)}</b>
        <span>${m.parameters ? `${compact(m.parameters)} weights` : ""}${m.gated ? " · gated" : ""}</span><span>${compact(m.downloads)} ↓</span></li>`).join("")
        || `<li class="hint">No text-generation models match.</li>`;
      this.list.querySelectorAll<HTMLLIElement>("li[data-id]").forEach((li) => li.addEventListener("click", () => this.open(li.dataset.id!)));
    } catch (e) { this.list.innerHTML = `<li class="error">${escape((e as Error).message)}</li>`; }
  }

  /** Open a model (hub id or local folder) and reload the page for it; edits to the current model are dropped. */
  private async open(id: string): Promise<void> {
    if (!id) return;
    this.list.innerHTML = `<li class="hint">Opening ${escape(id)}…</li>`;
    try {
      await tool("open_model", { model: id });
      location.reload();
    } catch (e) { this.list.innerHTML = `<li class="error">${escape((e as Error).message)}</li>`; }
  }
}
