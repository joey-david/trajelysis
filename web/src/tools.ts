// The toolbox on the left of the screen: a rail of icons, one per way of looking into the model, that widens into
// the chosen tool. It stays open while you work the map, and narrows back on a second click of the icon, the close
// button or Escape; another icon turns it over to that tool.

import type { Activity } from "./activity";
import type { Answer } from "./chat";
import { AblationPane, AttentionPane, AttributionPane, LensPane, LogitLensPane, type Pane } from "./panes";

const $ = <T extends HTMLElement>(sel: string) => document.querySelector(sel) as T;

const NAMES = { lens: "Logit lens", attribution: "Attribution", ablation: "Head ablation", attention: "Attention", word: "Word" };
export type ToolName = keyof typeof NAMES;

export class Toolbox {
  readonly logit = new LogitLensPane();
  readonly attribution = new AttributionPane();
  readonly ablation = new AblationPane();
  readonly attention: AttentionPane;
  readonly word = new LensPane();
  current: ToolName | null = null;
  private answer: Answer | null = null;
  /** Called when the open tool, or what it lights on the map, changes. */
  onChange: () => void = () => {};

  constructor(layers: number, heads: number) {
    this.attention = new AttentionPane(layers, heads);
    // The rail's height, measured once, so the glass can grow from it to the full height and back.
    $("#tools").style.setProperty("--rail", `${$("#tools .rail").scrollHeight}px`);
    document.querySelectorAll<HTMLButtonElement>("#tools [data-tool]").forEach((b) => b.addEventListener("click", () => this.open(b.dataset.tool as ToolName)));
    $("#tool-close").addEventListener("click", () => this.close());
    addEventListener("keydown", (e) => {
      if (e.key !== "Escape" || !this.current || e.defaultPrevented) return;
      this.close();
      e.stopPropagation(); // not also a step out on the map
    }, true);
    this.attribution.onData = this.ablation.onData = () => this.onChange();
  }

  /** Each tool's pane, by name. */
  private get panes(): Record<ToolName, Pane> {
    return { lens: this.logit, attribution: this.attribution, ablation: this.ablation, attention: this.attention, word: this.word };
  }

  private icon(name: ToolName | null): HTMLElement | null {
    return name ? $(`#tools [data-tool="${name}"]`) : null;
  }

  /** Units clicked in any pane fly to themselves. */
  set onPick(f: (layer: number, role: "down" | "o", index: number) => void) {
    for (const p of Object.values(this.panes)) p.onPick = f;
  }

  /** Open a tool, or close it if it is the one open. */
  open(name: ToolName): void {
    if (this.current === name) { this.close(); return; }
    const opening = !this.current;
    this.current = name;
    for (const n of Object.keys(this.panes)) $(`#${n}-pane`).hidden = n !== name;
    $("#tool-title").textContent = NAMES[name];
    document.querySelectorAll("#tools [data-tool]").forEach((b) => b.classList.toggle("on", b === this.icon(name)));
    if (opening) {
      document.body.classList.add("tooling");
      dispatchEvent(new Event("resize")); // the free space beside the tools changed
    }
    this.panes[name].refresh(this.answer);
    this.onChange();
  }

  close(): void {
    if (!this.current) return;
    this.current = null;
    document.querySelectorAll("#tools [data-tool]").forEach((b) => b.classList.remove("on"));
    // The panes go once the glass has narrowed over them.
    setTimeout(() => { if (!this.current) document.querySelectorAll<HTMLElement>(".tool-body .pane").forEach((p) => { p.hidden = true; }); }, 500);
    document.body.classList.remove("tooling");
    dispatchEvent(new Event("resize"));
    this.onChange();
  }

  /** The answer moved on: the open tool fetches again. */
  refresh(answer: Answer | null): void {
    this.answer = answer;
    if (this.current) this.panes[this.current].refresh(answer);
  }

  /** The model was edited: every tool's last result may be out of date. */
  forget(): void {
    for (const p of Object.values(this.panes)) p.forget();
    this.refresh(this.answer);
  }

  /** What the open tool lights on the map, and how the key names it. */
  get lit(): { a: Activity; label: string } | null {
    if (this.current === "attribution" && this.attribution.data) return { a: this.attribution.activity, label: `writing “${this.attribution.data.chosen.trim()}”` };
    if (this.current === "ablation" && this.ablation.data) return { a: this.ablation.activity, label: `needed for “${this.ablation.data.chosen.trim()}”` };
    return null;
  }
}
