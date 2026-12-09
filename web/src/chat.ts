// Talk to the model and watch it answer one step at a time. The conversation sits in a sheet on the right; the
// bar at the bottom steps the answer: by op (heads, attention, neurons, the layer's output), sublayer, layer,
// token or the whole answer, or to any later point of the pass clicked on its timeline. Between steps the answer
// waits inside the forward pass, so edits made then (from here, or by an agent) act on what runs next. Earlier
// points of the pass can be looked back at (← or a click behind now) from what was recorded, without rerunning.

import { type Pass, type Packed, type Step, heatCss, unpack } from "./activity";
import { tool } from "./api";
import { Glass } from "./glass";
import { AttentionPane, LensPane } from "./panes";

const $ = <T extends HTMLElement>(sel: string) => document.querySelector(sel) as T;
const pct = (p: number) => (p >= 0.995 ? "100%" : p >= 0.1 ? `${Math.round(p * 100)}%` : p >= 0.001 ? `${(p * 100).toFixed(1)}%` : "<0.1%");
const shown = (t: string) => JSON.stringify(t).slice(1, -1).replace(/\\"/g, '"'); // newlines as \n
const escape = (s: string) => s.replace(/[&<>"]/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[ch]!);

type Kind = "embedding" | "heads" | "attention" | "neurons" | "layer" | "token" | "done";
interface Event { kind: Kind; index: number; layer: number | null }
interface Lens { kind: Kind; index: number; top: [string, number, number][] }
/** What compare_pass finds (see probes.py): the last token rerun on the model as it is now, against the record. */
export interface Diff {
  reads: string; chose: string; before: [string, number][]; after: [string, number][]; kl: number;
  stream: { layer: number; change: number }[]; first_changed_layer: number | null;
  map: { neurons: Record<string, Packed>; heads: Record<string, Packed> };
}

export interface Answer {
  event: Event | null; pass: number; prompt: number; template: boolean;
  tokens: [string, boolean, number][];
  record: (Pass & { lens: Lens[]; token: string | null; curve: (number | null)[] | null }) | null;
}

const SUB: Record<Kind, number> = { embedding: 3, heads: 0, attention: 1, neurons: 2, layer: 3, token: 3, done: 3 };
const GRAINS = ["op", "sublayer", "layer", "token", "answer"];
const STOPS = ["heads", "attention", "neurons", "layer"] as const;
const PLACE: Record<string, string> = { heads: "heads computed", attention: "after attention", neurons: "neurons computed", layer: "done" };

/** A point of the pass on the timeline: 0 the embedding, 4i+1..4i+4 layer i's stops, 4L+1 the token chosen. */
const posOf = (e: Event, layers: number) =>
  e.kind === "embedding" ? 0 : e.kind === "token" || e.kind === "done" ? 4 * layers + 1 : 4 * e.index + 1 + STOPS.indexOf(e.kind as (typeof STOPS)[number]);

export class Chat {
  private panel = $("#chat");
  private log = $("#chat-log");
  private input = $<HTMLTextAreaElement>("#chat-form textarea");
  private transport = $("#transport");
  private timeline = $<HTMLCanvasElement>("#t-timeline");
  private messages: { role: string; content: string }[] = [];
  private answer: Answer | null = null;
  private grain = "sublayer";
  private tokens = 64;
  private scope: "pass" | "edit" = "pass"; // silencing acts on this pass only, or edits the model from now on
  private head = -1; // the head whose attention shades the conversation; -1 picks the strongest
  private playing = false;
  private busy = false;
  private hoverPos = -1;
  private back: number | null = null; // an earlier point of the pass being looked at
  private diff: Diff | null = null; // what the edits since the last token changed, while shown
  private attention: AttentionPane;
  private lens = new LensPane();
  private sheet = new Glass(this.panel, () => $("#dock"), () => false); // the map folds it away on a click (see main)
  private menu = new Glass($("#chat-menu"), () => $("#chat-options"));
  private tabName = "talk";
  /** Called when the Word tab comes or goes. */
  onTab: (word: boolean) => void = () => {};
  /** Called with what the edits changed (null: nothing shown), to light the map. */
  onDiff: (diff: Diff | null) => void = () => {};
  /** Called with the answer and where its pass stands, to light the map; nulls when there is none. */
  onStep: (answer: Answer | null, pass: Pass | null, step: Step | null) => void = () => {};

  constructor(private model: string, layers: number, heads: number) {
    this.attention = new AttentionPane(layers, heads);
    this.seg("#sheet-tabs", (b) => this.tab(b.dataset.tab!));
    $("#t-diff").addEventListener("click", () => this.compare(!this.diff));
    $("#session-save").addEventListener("click", () => this.save());
    $("#session-open").addEventListener("click", () => $("#session-file").click());
    $("#session-file").addEventListener("change", () => this.open());
    // A session opened on another model reloads the page; its conversation waits here.
    const waiting = sessionStorage.getItem("loupe-conversation");
    if (waiting) { sessionStorage.removeItem("loupe-conversation"); setTimeout(() => { this.show(true); this.restore(JSON.parse(waiting)); }); }
    $("#chat-open").addEventListener("click", () => this.show(true));
    $("#chat-clear").addEventListener("click", () => { this.menu.show(false); this.clear(); });
    $("#chat-options").addEventListener("click", () => this.menu.show(!this.menu.shown));
    this.seg("#chat-length", (b) => { this.tokens = Number(b.dataset.n); });
    this.grains();
    this.sheet.onToggle = (on) => this.toggled(on);
    $("#chat-form").addEventListener("submit", (e) => { e.preventDefault(); this.send(); });
    this.input.addEventListener("input", () => this.fit());
    this.input.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); this.send(); }
      e.stopPropagation(); // typing is not a map shortcut
    });
    this.fit();
    $("#t-step").addEventListener("click", () => this.step());
    $("#t-play").addEventListener("click", () => this.play());
    $("#context").addEventListener("click", (e) => this.contextClick(e));
    this.timeline.addEventListener("pointermove", (e) => { this.hoverPos = this.posAt(e); this.drawTimeline(); });
    this.timeline.addEventListener("pointerleave", () => { this.hoverPos = -1; this.drawTimeline(); });
    this.timeline.addEventListener("click", (e) => this.runTo(this.posAt(e)));
    $("#t-where").addEventListener("click", () => { if (this.back !== null) { this.back = null; this.render(); } });
    addEventListener("resize", () => this.drawTimeline());
    addEventListener("keydown", (e) => {
      if (this.transport.hidden || e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement || e.metaKey || e.ctrlKey) return;
      if (e.key === "ArrowRight") {
        if (this.back === null) this.step();
        else this.look(this.back + 1);
      } else if (e.key === "ArrowLeft") this.look((this.back ?? this.now()) - 1);
      else if (e.key === " ") this.play();
      else if (e.key === "[" || e.key === "]") {
        const i = Math.min(GRAINS.length - 1, Math.max(0, GRAINS.indexOf(this.grain) + (e.key === "]" ? 1 : -1)));
        $<HTMLButtonElement>(`#t-grain button[data-grain="${GRAINS[i]}"]`).click();
      } else return;
      e.preventDefault();
      e.stopImmediatePropagation();
    });
  }

  /** A segmented control: one button on at a time. */
  private seg(sel: string, pick: (b: HTMLButtonElement) => void): void {
    const buttons = document.querySelectorAll<HTMLButtonElement>(`${sel} button`);
    buttons.forEach((b) => b.addEventListener("click", () => {
      buttons.forEach((x) => x.classList.toggle("on", x === b));
      b.blur(); // arrow keys step the answer, not this control
      pick(b);
    }));
  }

  /** How far a step goes: only the choice made shows, and a click on it opens the others out beside it. */
  private grains(): void {
    const box = $("#t-grain");
    box.addEventListener("click", (e) => {
      const b = (e.target as HTMLElement).closest<HTMLButtonElement>("button");
      if (!b) return;
      b.blur(); // arrow keys step the answer, not this control
      if (!box.classList.contains("open")) { box.classList.add("open"); return; }
      box.querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
      this.grain = b.dataset.grain!;
      box.classList.remove("open");
    });
    addEventListener("pointerdown", (e) => { if (!box.contains(e.target as Node)) box.classList.remove("open"); });
  }

  private fit(): void {
    this.input.style.height = "auto";
    this.input.style.height = `${this.input.scrollHeight}px`;
    $<HTMLButtonElement>("#chat-form .send").disabled = !this.input.value.trim() || this.busy;
  }

  /** Open the sheet, grown out of the dock, or fold it back; the answer and its stepping bar stay either way. */
  show(on: boolean): void { this.sheet.show(on); }

  /** However the sheet opened or closed (here, Escape, a click on the map): make room for it, or give it back. */
  private toggled(on: boolean): void {
    document.body.classList.toggle("talking", on);
    dispatchEvent(new Event("resize")); // the free space beside the sheet changed
    if (on) { if (this.tabName === "talk") this.input.focus(); this.render(); }
  }

  /** The model was edited elsewhere: show the paused pass as it now stands, and what the edits change. */
  async refresh(): Promise<void> {
    if (this.answer?.event && !this.busy) await this.fetch();
    if (this.diff) await this.compare(true);
  }

  private tab(name: string): void {
    const talk = name === "talk";
    this.tabName = name;
    this.log.hidden = $("#chat-form").hidden = !talk;
    $("#attention-pane").hidden = name !== "attention";
    $("#word-pane").hidden = name !== "word";
    document.body.classList.toggle("wide", !talk);
    dispatchEvent(new Event("resize")); // the free space beside the sheet changed
    if (name === "word") $<HTMLInputElement>("#word").focus();
    this.onTab(name === "word");
    this.attention.refresh(this.answer);
    this.lens.refresh(this.answer);
  }

  /** Show (or hide) what the edits made since the last token change in it: rerun it and compare. */
  private async compare(on: boolean): Promise<void> {
    $("#t-diff").classList.toggle("on", on);
    if (!on) { this.diff = null; this.onDiff(null); this.renderContext(); return; }
    const r = await fetch("/api/diff");
    if (!r.ok) {
      this.diff = null;
      $("#t-diff").classList.remove("on");
      this.renderContext((await r.json()).detail);
      return;
    }
    this.diff = await r.json();
    this.onDiff(this.diff);
    this.renderContext();
  }

  /** Download the model, its edits and the conversation as a file to open again later or elsewhere. */
  private async save(): Promise<void> {
    const saved = await (await fetch("/api/session")).json(), a = this.answer;
    const unfinished = a?.event && a.event.kind !== "done" && this.messages.at(-1)?.role === "user";
    const conversation = unfinished ? [...this.messages, { role: "assistant", content: a!.tokens.slice(a!.prompt).filter(([, sp]) => !sp).map(([t]) => t).join("") }] : this.messages;
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob([JSON.stringify({ ...saved, conversation }, null, 1)], { type: "application/json" }));
    link.download = `loupe-${saved.model.split("/").pop()}-${new Date().toISOString().slice(0, 10)}.json`;
    link.click();
    URL.revokeObjectURL(link.href);
    this.menu.show(false);
  }

  /** Open a session file: the server opens its model and replays its edits; the conversation comes back here. */
  private async open(): Promise<void> {
    const input = $<HTMLInputElement>("#session-file"), file = input.files?.[0];
    input.value = "";
    this.menu.show(false);
    if (!file) return;
    let saved: { model: string; conversation?: { role: string; content: string }[] };
    try { saved = JSON.parse(await file.text()); } catch { this.note("That file is not a Loupe session.", true); return; }
    this.note(saved.model === this.model ? "Replaying the session's edits…" : `Opening ${saved.model} and replaying its edits…`);
    const r = await fetch("/api/session", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(saved) });
    if (!r.ok) { this.note((await r.json()).detail ?? "Could not open the session.", true); return; }
    if (saved.model !== this.model) { // another model: the page must be rebuilt for it
      sessionStorage.setItem("loupe-conversation", JSON.stringify(saved.conversation ?? []));
      location.reload();
      return;
    }
    this.restore(saved.conversation ?? []);
  }

  /** Show a saved conversation; the next message carries on from it. */
  private restore(messages: { role: string; content: string }[]): void {
    this.playing = false;
    this.messages = messages;
    this.answer = null;
    this.log.innerHTML = messages.map((m) => `<p class="note"><b>${m.role === "user" ? "You" : "Model"}</b><br>${escape(m.content)}</p>`).join("") ||
      `<p class="note">Session opened with its edits.</p>`;
    this.render();
  }

  private clear(): void {
    this.playing = false;
    this.messages = [];
    this.answer = null;
    this.log.innerHTML = "";
    this.render();
    this.input.focus();
  }

  private async send(): Promise<void> {
    const text = this.input.value.trim();
    if (!text || this.busy) return;
    if (this.answer?.event && this.answer.event.kind !== "done") this.keepAnswer(); // kept as far as it got
    this.messages.push({ role: "user", content: text });
    this.input.value = "";
    this.busy = true;
    this.fit();
    this.note("Starting the answer…");
    try {
      await tool("start_answer", { messages: this.messages, tokens: this.tokens, template: $<HTMLInputElement>("#chat-format").checked });
      await this.fetch();
      if (!this.answer!.template) $<HTMLInputElement>("#chat-format").checked = false; // the model has no chat format
    } catch (err) {
      this.messages.pop();
      this.note((err as Error).message, true);
    } finally {
      this.busy = false;
      this.fit();
    }
  }

  private keepAnswer(): void {
    const a = this.answer!;
    this.messages.push({ role: "assistant", content: a.tokens.slice(a.prompt).filter(([, sp]) => !sp).map(([t]) => t).join("") });
  }

  private note(text: string, error = false): void {
    this.log.querySelector(".empty")?.remove();
    const p = document.createElement("p");
    p.className = error ? "note error" : "note";
    p.textContent = text;
    this.log.append(p);
    this.log.scrollTop = this.log.scrollHeight;
  }

  private async fetch(): Promise<void> {
    this.answer = await (await fetch("/api/answer")).json();
    if (this.answer?.event?.kind === "done" && this.messages.at(-1)?.role === "user") this.keepAnswer();
    this.render();
  }

  private async go(args: Record<string, unknown>): Promise<boolean> {
    if (this.busy || !this.answer?.event || this.answer.event.kind === "done") return false;
    this.busy = true;
    this.back = null;
    if (this.diff) this.compare(false); // it was about the token before this step
    try {
      await tool("step", args);
      await this.fetch();
    } catch (err) {
      this.note((err as Error).message, true);
      return false;
    } finally {
      this.busy = false;
    }
    return (this.answer as Answer | null)?.event?.kind !== "done"; // fetch replaced it
  }

  private step(): Promise<boolean> { return this.go({ until: this.grain }); }

  /** Where the pass is paused, on the timeline. */
  private now(): number { const a = this.answer; return a?.event && a.record ? posOf(a.event, a.record.order.length) : 0; }

  /** Look at an earlier point of the pass; at or past now, back to the live pass. */
  private look(pos: number): void {
    if (!this.answer?.event) return;
    this.back = pos >= this.now() ? null : Math.max(0, pos);
    this.render();
  }

  /** Run on to a later point of this pass, picked on the timeline. */
  private runTo(pos: number): void {
    const e = this.answer?.event, L = this.answer?.record?.order.length ?? 0;
    if (!e) return;
    if (pos <= posOf(e, L)) { this.look(pos); return; }
    if (pos > 4 * L) this.go({ until: "token" });
    else this.go({ to: { index: Math.floor((pos - 1) / 4), kind: STOPS[(pos - 1) % 4] } });
  }

  private async play(): Promise<void> {
    if (this.playing) { this.playing = false; return; }
    this.playing = true;
    $("#t-play").classList.add("playing");
    while (this.playing && (await this.step())) await new Promise((r) => setTimeout(r, this.grain === "answer" ? 0 : 320));
    this.playing = false;
    $("#t-play").classList.remove("playing");
  }

  /** Heads and neurons at their stops: silence them, or pick whose attention shades the conversation. */
  private async contextClick(click: MouseEvent): Promise<void> {
    const t = click.target as HTMLElement, e = this.answer?.event;
    if (!e || this.busy) return;
    if (t.dataset.scope) {
      this.scope = t.dataset.scope as "pass" | "edit";
      this.renderContext();
      return;
    }
    let units: number[] = [];
    if (t.dataset.h !== undefined) {
      const h = Number(t.dataset.h);
      if (e.kind !== "heads") { this.head = h; this.attention.pick(e.layer!, h); this.render(); return; }
      units = [h];
    } else if (t.dataset.silence !== undefined && e.kind === "neurons") {
      const v = unpack(this.answer!.record!.neurons[String(e.index)]);
      units = Array.from(v.keys()).sort((i, j) => Math.abs(v[j]) - Math.abs(v[i])).slice(0, 20);
    } else return;
    this.busy = true;
    try {
      if (this.scope === "edit") await tool(e.kind === "heads" ? "edit_heads" : "edit_neurons", { layer: e.layer, [e.kind === "heads" ? "heads" : "neurons"]: units, op: "scale", value: 0 });
      await tool("poke", { units, op: "scale", value: 0 }); // the paused pass has already passed the edit's hook
    } catch (err) {
      this.note((err as Error).message, true);
    } finally {
      this.busy = false;
    }
    await this.fetch();
  }

  private render(): void {
    const a = this.answer;
    if (!a?.event || !a.record) {
      if (!this.log.childElementCount) this.log.innerHTML = `<p class="empty">Ask something. The answer then waits inside the model, and you step it forward from the bar below: by heads, attention, neurons, layer, token or the whole answer. Whatever you change while it waits acts on what runs next.</p>`;
      this.transport.hidden = true;
      this.onStep(null, null, null);
      return;
    }
    const r = a.record, L = r.order.length, live = a.event;
    // Looking back: the stop at that point of the pass, as the record has it.
    const e: Event = this.back === null ? live : this.back === 0 ? { kind: "embedding", index: -1, layer: null }
      : { kind: STOPS[(this.back - 1) % 4], index: Math.floor((this.back - 1) / 4), layer: r.order[Math.floor((this.back - 1) / 4)] };
    const ended = e.kind === "token" || e.kind === "done", made = live.kind === "token" || live.kind === "done";
    this.transport.hidden = false;
    // The conversation as the model's tokens; the one being read is ringed.
    const reading = a.tokens.length - 1 - (made ? 1 : 0);
    this.log.innerHTML = a.tokens.map(([t, special], i) =>
      `<span data-i="${i}" class="${special ? "special" : ""}${i >= a.prompt ? " reply" : ""}${i === reading ? " read" : ""}${made && i === a.tokens.length - 1 ? " made" : ""}">${escape(t)}</span>`).join("");
    const head = this.shadeByHead(a, e);
    this.log.querySelector(".read")?.scrollIntoView({ block: "nearest" });
    // Where the pass stands, and what the model would say if it stopped here.
    const at = e.kind === "embedding" ? "Embedding" : ended ? (e.kind === "done" ? "Answer finished" : "Token chosen") : `Layer ${e.layer}`;
    const what = e.kind === "heads" || e.kind === "attention" || e.kind === "neurons" || e.kind === "layer" ? ` ${PLACE[e.kind]}` : "";
    $("#t-where").innerHTML = this.back === null ? `${escape(at)}<span class="muted">${escape(what)}, reading “${escape(shown(a.tokens[Math.max(0, reading)][0]))}”</span>`
      : `Looking back: ${escape(at)}<span class="muted">${escape(what)}. → or click here for now</span>`;
    $("#t-where").classList.toggle("back", this.back !== null);
    $("#t-where").title = `Pass ${a.pass}: the model reads “${shown(a.tokens[Math.max(0, reading)][0])}” and makes token ${a.tokens.length - a.prompt + (ended ? 0 : 1)}${head >= 0 ? `; the conversation is shaded by how much head ${head} read each token` : ""}`;
    const lensPos = (l: Lens) => (l.kind === "embedding" ? 0 : 4 * l.index + 1 + STOPS.indexOf(l.kind as (typeof STOPS)[number]));
    const lens = [...r.lens].reverse().find((l) => l.top.length && (this.back === null || lensPos(l) <= this.back));
    $("#t-lens").innerHTML = lens ? `${ended ? "Chose" : "Would say"} ` +
      lens.top.slice(0, 4).map(([w, p]) => `<b>${escape(shown(w))}</b> ${pct(p)}`).join(", ") : "&nbsp;";
    $<HTMLButtonElement>("#t-step").disabled = $<HTMLButtonElement>("#t-play").disabled = live.kind === "done";
    this.renderContext();
    this.drawTimeline();
    if (e.kind === "heads" || e.kind === "attention") this.attention.follow(e.layer, head >= 0 ? head : this.strongest(e));
    this.attention.refresh(a);
    this.lens.refresh(a);
    const step: Step = { index: e.kind === "embedding" ? -1 : ended ? L : e.index, sub: SUB[e.kind] };
    this.onStep(a, r, step);
  }

  /** At attention, shade the conversation by how much one head (the strongest unless picked) read each token. */
  private shadeByHead(a: Answer, e: Event): number {
    const attn = e.kind === "attention" ? a.record!.attn[String(e.index)] : undefined;
    const heads = a.record!.heads[String(e.index)];
    if (!attn || !heads) return -1;
    const sizes = unpack(heads), head = this.head >= 0 && this.head < sizes.length ? this.head : sizes.indexOf(Math.max(...sizes));
    const w = unpack(attn as Packed), n = w.length / attn.shape[0], row = w.subarray(head * n, (head + 1) * n);
    this.log.querySelectorAll<HTMLSpanElement>("span[data-i]").forEach((el) => {
      const i = Number(el.dataset.i);
      if (i < n) el.style.setProperty("--a", Math.sqrt(row[i]).toFixed(3));
    });
    return head;
  }

  /** The strip at the top of the bar, at stops where something can be changed: the heads, or the neurons. */
  private strongest(e: Event): number {
    const heads = this.answer?.record?.heads[String(e.index)];
    if (!heads) return 0;
    const v = unpack(heads);
    return v.indexOf(Math.max(...v));
  }

  /** The strip at the top of the bar: what the edits changed, while compared; else, at stops where something can be
   *  changed, the heads or the neurons. `problem` explains why a comparison could not be made. */
  private renderContext(problem?: string): void {
    const box = $("#context"), fold = (open: boolean) => $("#context-fold").classList.toggle("open", open); // it slides open above the timeline
    if (problem || this.diff) {
      fold(true);
      if (problem) { box.innerHTML = `<span class="label">${escape(problem)}</span>`; return; }
      const d = this.diff!, [b] = d.before, [f] = d.after;
      const same = d.kl < 1e-4;
      box.innerHTML = `<span class="label">After “${escape(shown(d.reads))}”: ${same ? "no change since" : `<b>${escape(shown(b[0]))}</b> ${pct(b[1])} → <b>${escape(shown(f[0]))}</b> ${pct(f[1])}, divergence ${d.kl.toPrecision(2)}${d.first_changed_layer !== null ? `, first changed at layer ${d.first_changed_layer}` : ""}`}</span><canvas title="How much the stream changed after each layer"></canvas>`;
      this.drawStream(box.querySelector("canvas")!, d.stream);
      return;
    }
    const a = this.answer, e = this.back === null ? a?.event : undefined; // nothing to change in the past
    const heads = e && (e.kind === "heads" || e.kind === "attention") ? a?.record?.heads[String(e.index)] : undefined;
    const scope = `<div class="seg small"><button data-scope="pass" class="${this.scope === "pass" ? "on" : ""}" title="Only the pass paused now">This pass</button><button data-scope="edit" class="${this.scope === "edit" ? "on" : ""}" title="Edit the model: every pass from now on">From now on</button></div>`;
    if (heads && e) {
      const v = unpack(heads), top = Math.max(...v) || 1, picked = e.kind === "attention" ? (this.head >= 0 ? this.head : v.indexOf(Math.max(...v))) : -1;
      const strip = Array.from(v, (x, h) => `<i data-h="${h}" class="${h === picked ? "on" : ""}${x === 0 ? " off" : ""}" style="background:${heatCss(x / top)}" title="head ${h}: output size ${x.toFixed(2)}"></i>`).join("");
      box.innerHTML = e.kind === "heads"
        ? `<span class="label">Heads of layer ${e.layer}: click to silence</span><div class="heads">${strip}</div>${scope}`
        : `<span class="label">Click a head to shade what it read</span><div class="heads">${strip}</div>`;
      fold(true);
    } else if (e?.kind === "neurons") {
      box.innerHTML = `<span class="label">Neurons of layer ${e.layer}</span><button class="btn" data-silence>Silence the 20 strongest</button>${scope}`;
      fold(true);
    } else fold(false);
  }

  /** One bar per layer: how much the edits changed the stream after it, relative to its size. */
  private drawStream(c: HTMLCanvasElement, stream: { layer: number; change: number }[]): void {
    const dpr = Math.min(devicePixelRatio, 2), W = c.clientWidth, H = c.clientHeight;
    c.width = W * dpr; c.height = H * dpr;
    const g = c.getContext("2d")!, top = Math.max(0.05, ...stream.map((s) => s.change)), w = W / Math.max(1, stream.length);
    g.scale(dpr, dpr);
    stream.forEach((s, i) => {
      const k = Math.min(1, s.change / top), h = Math.max(1, k * (H - 2));
      g.fillStyle = s.change > 0.01 ? heatCss(0.3 + 0.7 * k) : "rgba(255,255,255,0.18)";
      g.fillRect(i * w + 0.5, H - h, Math.max(1, w - 1), h);
    });
  }

  private posAt(e: MouseEvent): number {
    const L = this.answer?.record?.order.length ?? 0, r = this.timeline.getBoundingClientRect();
    return Math.round(((e.clientX - r.left - 10) / (r.width - 20)) * (4 * L + 1));
  }

  /** The pass as a strip: how sure the model is at each point (its top guess, or at the end the token it chose),
   *  lit up to where the pass stands; layer ticks ahead; the point under the cursor named. */
  private drawTimeline(): void {
    const a = this.answer, c = this.timeline;
    if (!a?.event || !a.record || this.transport.hidden) return;
    const dpr = Math.min(devicePixelRatio, 2), W = c.clientWidth, H = c.clientHeight;
    c.width = W * dpr; c.height = H * dpr;
    const g = c.getContext("2d")!;
    g.scale(dpr, dpr);
    const r = a.record, L = r.order.length, N = 4 * L + 1, now = posOf(a.event, L), back = this.back;
    const x = (pos: number) => 10 + (pos / N) * (W - 20), y = (p: number) => H - 6 - p * (H - 12);
    g.fillStyle = "rgba(0,0,0,0.28)";
    g.beginPath(); g.roundRect(0, 0, W, H, 16); g.fill();
    // Ticks: every layer, taller every fourth.
    for (let i = 0; i <= L; i++) {
      g.fillStyle = 4 * i + 1 > now ? "rgba(255,255,255,0.16)" : "rgba(255,255,255,0.3)";
      g.fillRect(Math.round(x(4 * i + 0.5)), i % 4 ? H - 9 : H - 13, 1, i % 4 ? 4 : 8);
    }
    // Sureness at each lens point.
    const pts: [number, number][] = [];
    const curve = r.curve && (a.event.kind === "token" || a.event.kind === "done") ? r.curve : null;
    r.lens.forEach((l, k) => {
      const p = curve ? curve[k] : l.top[0]?.[1];
      if (p === null || p === undefined) return;
      const pos = l.kind === "embedding" ? 0 : 4 * l.index + 1 + STOPS.indexOf(l.kind as (typeof STOPS)[number]);
      pts.push([x(pos), y(p)]);
    });
    if (pts.length) {
      const fill = g.createLinearGradient(0, 0, W, 0);
      [0, 0.25, 0.5, 0.75, 1].forEach((t) => fill.addColorStop(t, heatCss(0.15 + 0.85 * t, 0.55)));
      g.fillStyle = fill;
      g.beginPath(); g.moveTo(pts[0][0], H - 6);
      pts.forEach(([px, py]) => g.lineTo(px, py));
      g.lineTo(pts.at(-1)![0], H - 6); g.closePath(); g.fill();
      g.strokeStyle = "rgba(255,255,255,0.85)"; g.lineWidth = 1.25;
      g.beginPath(); pts.forEach(([px, py], i) => (i ? g.lineTo(px, py) : g.moveTo(px, py))); g.stroke();
    }
    // Now, the point looked back at, and the point under the cursor.
    g.fillStyle = "#fff";
    g.fillRect(Math.round(x(now)) - 1, 4, 2, H - 8);
    if (back !== null) {
      g.strokeStyle = "#fff"; g.lineWidth = 1.5;
      g.beginPath(); g.arc(x(back), H / 2, 5, 0, 2 * Math.PI); g.stroke();
    }
    g.font = "500 11px -apple-system, sans-serif"; g.textBaseline = "top";
    const label = (text: string, at: number, colour: string) => {
      const w = g.measureText(text).width, lx = Math.min(W - w - 8, Math.max(8, at - w / 2));
      g.fillStyle = "rgba(16,18,22,0.85)"; g.fillRect(lx - 4, 3, w + 8, 15);
      g.fillStyle = colour; g.fillText(text, lx, 5);
    };
    if (curve && r.token) label(`chance of “${shown(r.token)}” through the pass`, W / 2, "rgba(238,241,245,0.75)");
    const h = this.hoverPos;
    if (h >= 0 && h <= N && h !== now) {
      g.fillStyle = "rgba(255,255,255,0.5)";
      g.fillRect(Math.round(x(h)), 4, 1, H - 8);
      const name = h === 0 ? "embedding" : h > 4 * L ? "the token" : `layer ${r.order[Math.floor((h - 1) / 4)]} ${PLACE[STOPS[(h - 1) % 4]]}`;
      label(h > now ? `Run to ${name}` : `Look back at ${name}`, x(h), h > now ? "#fff" : "rgba(238,241,245,0.75)");
    }
    c.style.cursor = h >= 0 && h !== now ? "pointer" : "default";
  }
}
