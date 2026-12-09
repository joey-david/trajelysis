// The Word tab's lookup: type a word and see the MLP neurons and attention heads tied to it, either by what their
// output can write towards it (from the weights) or by what they wrote towards it over the latest answer. The
// scores light the map while the tab is the one chosen; clicking a unit flies to it.

import { Activity, type Packed, heatCss, unpack } from "./activity";

const $ = <T extends HTMLElement>(sel: string) => document.querySelector(sel) as T;
const escape = (s: string) => s.replace(/[&<>"]/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[ch]!);
const shown = (t: string) => JSON.stringify(t).slice(1, -1);

const NOTE = "The neurons and heads whose output pushes the model to say the word light up on the map; click one to go to it.";

interface Unit { layer: number; neuron?: number; head?: number; score: number }
interface Found {
  tokens: string[]; source: string; neurons: Unit[]; heads: Unit[];
  map: { neurons: Record<string, Packed>; heads: Record<string, Packed> };
}

export class Concept {
  private input = $<HTMLInputElement>("#word");
  private source = "weights";
  private found: Found | null = null;
  private asked = 0;
  readonly activity = new Activity();
  text = ""; // the word whose units are lit
  active = false; // the Word tab is the one chosen
  /** Called when what the box lights changes (null: nothing), and when a unit is picked. */
  onChange: (activity: Activity | null) => void = () => {};
  onPick: (layer: number, role: "down" | "o", index: number) => void = () => {};

  constructor() {
    $("#word-form").addEventListener("submit", (e) => { e.preventDefault(); this.ask(); });
    this.input.addEventListener("keydown", (e) => e.stopPropagation()); // typing is not a map shortcut
    this.input.addEventListener("input", () => { if (!this.input.value) this.clear(); });
    const buttons = document.querySelectorAll<HTMLButtonElement>("#concept-source button");
    buttons.forEach((b) => b.addEventListener("click", () => {
      buttons.forEach((x) => x.classList.toggle("on", x === b));
      this.source = b.dataset.source!;
      if (this.input.value.trim()) this.ask();
    }));
    $(".concept-lists").addEventListener("click", (e) => {
      const b = (e.target as HTMLElement).closest<HTMLButtonElement>("button[data-layer]");
      if (b) this.onPick(Number(b.dataset.layer), b.dataset.role as "down" | "o", Number(b.dataset.index));
    });
  }

  get lit(): Activity | null { return this.active && this.found ? this.activity : null; }

  /** No word: nothing listed or lit. */
  private clear(): void {
    this.found = null;
    this.text = "";
    $(".concept-lists").innerHTML = "";
    this.note(NOTE);
    this.onChange(null);
  }

  private note(text: string, error = false): void {
    const p = $("#word-note");
    p.textContent = text;
    p.classList.toggle("error", error);
  }

  private async ask(): Promise<void> {
    const text = this.input.value.trim();
    if (!text) return;
    const id = ++this.asked;
    this.note("Looking…");
    const r = await fetch(`/api/concept?text=${encodeURIComponent(text)}&source=${this.source}`);
    if (id !== this.asked) return; // a newer question was asked meanwhile
    if (!r.ok) {
      this.found = null;
      $(".concept-lists").innerHTML = "";
      this.note((await r.json()).detail ?? "Lookup failed", true);
      this.onChange(null);
      return;
    }
    this.found = await r.json();
    this.text = text;
    const f = this.found!;
    const byLayer = (rec: Record<string, Packed>) => new Map(Object.entries(rec).map(([l, p]) => [Number(l), unpack(p)]));
    this.activity.setUnits(byLayer(f.map.neurons), byLayer(f.map.heads), [0.98, 0.6]); // only the closest light up
    this.note(f.source === "weights" ? "Ranked by how closely each unit's output points at the word. Lit on the map; click one to go to it."
      : "Ranked by how much each unit pushed towards the word over the latest answer. Lit on the map; click one to go to it.");
    this.render(f);
    this.onChange(this.lit);
  }

  private render(f: Found): void {
    const list = (units: Unit[], role: "down" | "o", name: string) => {
      const top = Math.max(...units.map((u) => u.score), 1e-9);
      return `<div><h4>${role === "down" ? "Neurons" : "Heads"}</h4>${units.map((u) => {
        const i = role === "down" ? u.neuron! : u.head!, k = Math.max(0, u.score / top);
        return `<button data-layer="${u.layer}" data-role="${role}" data-index="${i}">layer ${u.layer} ${name} ${i}<span>${u.score.toPrecision(3)}</span><i style="width:${(100 * k).toFixed(0)}%;background:${heatCss(k)}"></i></button>`;
      }).join("")}</div>`;
    };
    $(".concept-lists").innerHTML = `<p class="tokens">As the tokens ${f.tokens.map((t) => `<b>“${escape(shown(t))}”</b>`).join(" and ")}</p>` +
      list(f.neurons, "down", "neuron") + list(f.heads, "o", "head");
  }
}
