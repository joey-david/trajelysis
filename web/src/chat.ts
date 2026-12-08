// Talk to the model and watch it answer one step at a time: heads, attention, neurons, a layer, a whole token or
// the whole answer. Between steps the answer waits inside the forward pass, so edits made then (from here, or
// by an agent) act on what runs next. Each step says what the model would answer if it stopped there (the
// stream read through the unembedding) and lights what has run on the map.

import { type Pass, type Packed, type Step, unpack } from "./activity";
import { tool } from "./api";

const $ = <T extends HTMLElement>(sel: string) => document.querySelector(sel) as T;
const pct = (p: number) => (p >= 0.995 ? "100%" : p >= 0.1 ? `${Math.round(p * 100)}%` : p >= 0.001 ? `${(p * 100).toFixed(1)}%` : "<0.1%");
const shown = (t: string) => JSON.stringify(t).slice(1, -1).replace(/\\"/g, '"'); // newlines as \n
const escape = (s: string) => s.replace(/[&<>"]/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[ch]!);

type Kind = "embedding" | "heads" | "attention" | "neurons" | "layer" | "token" | "done";
interface Event { kind: Kind; index: number; layer: number | null }
interface Lens { kind: Kind; index: number; top: [string, number][] }
interface Answer {
  event: Event | null; pass: number; prompt: number; template: boolean;
  tokens: [string, boolean][];
  record: (Pass & { lens: Lens[]; token: string | null; curve: (number | null)[] | null }) | null;
}

const SUB: Record<Kind, number> = { embedding: 3, heads: 0, attention: 1, neurons: 2, layer: 3, token: 3, done: 3 };

export class Chat {
  private panel = $("#chat");
  private log = $("#chat-log");
  private input = $<HTMLTextAreaElement>("#chat-form textarea");
  private messages: { role: string; content: string }[] = [];
  private answer: Answer | null = null;
  private grain = "sublayer";
  private head = -1; // the head whose attention shades the tokens; -1 picks the strongest
  private playing = false;
  private busy = false;
  /** Called with the pass and where it stands, to light the map; null when the panel closes. */
  onStep: (pass: Pass | null, step: Step | null, follow: boolean) => void = () => {};

  constructor() {
    $("#chat-open").addEventListener("click", () => this.show(this.panel.hidden));
    $("#chat .close").addEventListener("click", () => this.show(false));
    $("#chat-form").addEventListener("submit", (e) => { e.preventDefault(); this.send(); });
    this.input.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); this.send(); }
      e.stopPropagation(); // typing is not a map shortcut
    });
    $("#chat-clear").addEventListener("click", () => this.clear());
    document.querySelectorAll<HTMLButtonElement>("#trace-grain button").forEach((b) => b.addEventListener("click", () => {
      this.grain = b.dataset.grain!;
      document.querySelectorAll("#trace-grain button").forEach((x) => x.classList.toggle("on", x === b));
    }));
    $("#trace-next").addEventListener("click", () => this.step());
    $("#trace-play").addEventListener("click", () => this.play());
    $("#trace-heads").addEventListener("click", (e) => this.clickHead(e));
    $("#trace-poke").addEventListener("click", () => this.silenceStrongest());
    addEventListener("keydown", (e) => {
      if (this.panel.hidden || !this.answer?.event || e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return;
      if (e.key === "ArrowRight") { e.preventDefault(); this.step(); }
    });
  }

  show(on: boolean): void {
    this.panel.hidden = !on;
    $("#chat-open").classList.toggle("on", on);
    if (on) { this.input.focus(); this.render(); } else { this.playing = false; this.onStep(null, null, false); }
  }

  /** The model was edited elsewhere: show the paused pass as it now stands. */
  async refresh(): Promise<void> {
    if (!this.panel.hidden && this.answer?.event && !this.busy) await this.fetch();
  }

  private clear(): void {
    this.playing = false;
    this.messages = [];
    this.answer = null;
    this.log.innerHTML = "";
    $("#trace").hidden = true;
    this.onStep(null, null, false);
    this.input.focus();
  }

  private async send(): Promise<void> {
    const text = this.input.value.trim();
    if (!text || this.busy) return;
    // An unfinished answer is kept as far as it got.
    if (this.answer?.event && this.answer.event.kind !== "done") this.keepAnswer();
    const plain = $<HTMLInputElement>("#chat-plain").checked;
    this.messages.push({ role: "user", content: text });
    this.input.value = "";
    this.busy = true;
    this.note("Loading the model and starting the answer…");
    try {
      await tool("start_answer", { messages: this.messages, tokens: Number($<HTMLSelectElement>("#chat-length").value), template: !plain });
      await this.fetch();
      if (!this.answer!.template) $<HTMLInputElement>("#chat-plain").checked = true;
    } catch (err) {
      this.messages.pop();
      this.note((err as Error).message, true);
    } finally {
      this.busy = false;
    }
  }

  private keepAnswer(): void {
    const a = this.answer!;
    this.messages.push({ role: "assistant", content: a.tokens.slice(a.prompt).filter(([, sp]) => !sp).map(([t]) => t).join("") });
  }

  private note(text: string, error = false): void {
    const p = document.createElement("p");
    p.className = error ? "error" : "hint";
    p.textContent = text;
    this.log.append(p);
    this.log.scrollTop = this.log.scrollHeight;
  }

  private async fetch(): Promise<void> {
    this.answer = await (await fetch("/api/answer")).json();
    if (this.answer?.event?.kind === "done" && this.messages.at(-1)?.role === "user") this.keepAnswer();
    this.render();
  }

  /** Run on to the next stop of the chosen size. */
  private async step(): Promise<boolean> {
    if (this.busy || !this.answer?.event || this.answer.event.kind === "done") return false;
    this.busy = true;
    try {
      await tool("step", { until: this.grain });
      await this.fetch();
    } catch (err) {
      this.note((err as Error).message, true);
      return false;
    } finally {
      this.busy = false;
    }
    return (this.answer as Answer | null)?.event?.kind !== "done"; // fetch replaced it
  }

  private async play(): Promise<void> {
    if (this.playing) { this.playing = false; return; }
    this.playing = true;
    $("#trace-play").textContent = "Pause";
    while (this.playing && (await this.step())) await new Promise((r) => setTimeout(r, this.grain === "answer" ? 0 : 450));
    this.playing = false;
    $("#trace-play").textContent = "Play";
  }

  /** At a heads stop, clicking a head silences it for this pass; otherwise it picks the head whose reading shows. */
  private async clickHead(click: MouseEvent): Promise<void> {
    const h = Number((click.target as HTMLElement).dataset.h);
    if (!Number.isFinite(h)) return;
    const e = this.answer?.event;
    if (e?.kind === "heads") {
      if ($<HTMLSelectElement>("#trace-scope").value === "edit") await tool("edit_heads", { layer: e.layer, heads: [h], op: "scale", value: 0 });
      await tool("poke", { units: [h], op: "scale", value: 0 }); // the paused pass has already passed the edit's hook
      await this.fetch();
    } else {
      this.head = h;
      this.render();
    }
  }

  private async silenceStrongest(): Promise<void> {
    const a = this.answer, e = a?.event;
    const packed = e && a.record?.neurons[String(e.index)];
    if (!packed || e.kind !== "neurons") return;
    const v = unpack(packed);
    const top = Array.from(v.keys()).sort((i, j) => Math.abs(v[j]) - Math.abs(v[i])).slice(0, 20);
    if ($<HTMLSelectElement>("#trace-scope").value === "edit") await tool("edit_neurons", { layer: e.layer, neurons: top, op: "scale", value: 0 });
    await tool("poke", { units: top, op: "scale", value: 0 }); // the paused pass has already passed the edit's hook
    await this.fetch();
  }

  private render(): void {
    const a = this.answer;
    if (!a?.event || !a.record) { this.onStep(null, null, false); return; }
    const e = a.event, r = a.record, L = r.order.length;
    $("#trace").hidden = false;
    // The conversation as the model's tokens; the one being read is underlined.
    const reading = a.tokens.length - 1 - (e.kind === "token" || e.kind === "done" ? 1 : 0);
    this.log.innerHTML = a.tokens.map(([t, special], i) =>
      `<span data-i="${i}" class="${special ? "special" : ""}${i >= a.prompt ? " reply" : ""}${i === reading ? " read" : ""}${(e.kind === "token" || e.kind === "done") && i === a.tokens.length - 1 ? " made" : ""}">${escape(t)}</span>`).join("");
    const place = { embedding: "before layer 0", heads: `layer ${e.layer}: heads computed`, attention: `layer ${e.layer}: after attention`,
      neurons: `layer ${e.layer}: neurons computed`, layer: `after layer ${e.layer}`, token: "pass done", done: "answer finished" }[e.kind];
    $("#trace-where").innerHTML = `Pass ${a.pass}, reading <b>${escape(shown(a.tokens[Math.max(0, reading)][0]))}</b><span>${escape(place)}</span>`;
    const lens = [...r.lens].reverse().find((l) => l.top.length);
    const made = e.kind === "token" || e.kind === "done" ? r.token : null;
    $("#trace-lens").innerHTML = lens ? `<span class="label">${made ? "Chose" : "Would say now"}</span>` +
      lens.top.map(([w, p]) => `<span class="cand${w === made ? " made" : ""}"><b>${escape(shown(w))}</b> ${pct(p)}</span>`).join("") : "";
    this.curve(r.curve, made);
    // Heads of the current layer, and the chosen head's reading of the earlier tokens.
    const heads = (e.kind === "heads" || e.kind === "attention") && r.heads[String(e.index)] ? unpack(r.heads[String(e.index)]) : null;
    const box = $("#trace-heads");
    box.hidden = !heads;
    let head = -1;
    if (heads) {
      const top = Math.max(...heads) || 1;
      head = this.head >= 0 && this.head < heads.length ? this.head : heads.indexOf(Math.max(...heads));
      box.innerHTML = `<span class="label">${e.kind === "heads" ? "Heads: click one to silence it" : "Heads"}</span>` +
        Array.from(heads, (v, h) => `<i data-h="${h}" class="${h === head && e.kind !== "heads" ? "on" : ""}${v === 0 ? " off" : ""}" style="--k:${(v / top).toFixed(3)}" title="head ${h}: output size ${v.toFixed(2)}"></i>`).join("");
    }
    $("#trace-silence").hidden = e.kind !== "neurons" && e.kind !== "heads";
    $("#trace-poke").hidden = e.kind !== "neurons";
    const attn = e.kind === "attention" && head >= 0 ? r.attn[String(e.index)] : undefined;
    if (attn) {
      const w = unpack(attn as Packed), n = w.length / attn.shape[0], row = w.subarray(head * n, (head + 1) * n);
      this.log.querySelectorAll<HTMLSpanElement>("span[data-i]").forEach((el) => {
        const i = Number(el.dataset.i);
        if (i < n) el.style.setProperty("--a", Math.sqrt(row[i]).toFixed(3));
      });
      $("#trace-where").insertAdjacentHTML("beforeend", `<span>tokens shaded by how much head ${head} read them</span>`);
    }
    this.log.querySelector(".read")?.scrollIntoView({ block: "nearest" });
    const done = e.kind === "done";
    ($("#trace-next") as HTMLButtonElement).disabled = done;
    ($("#trace-play") as HTMLButtonElement).disabled = done;
    const step: Step = { index: e.kind === "embedding" ? -1 : e.kind === "token" || e.kind === "done" ? L : e.index, sub: SUB[e.kind] };
    this.onStep(r, step, $<HTMLInputElement>("#trace-follow").checked);
  }

  /** At the end of a pass: how sure each point of it was of the token it chose, where the answer formed. */
  private curve(points: (number | null)[] | null, made: string | null): void {
    const c = $<HTMLCanvasElement>("#trace-curve");
    c.hidden = !points || !made;
    if (!points || !made) return;
    const dpr = Math.min(devicePixelRatio, 2), w = c.clientWidth, h = c.clientHeight;
    c.width = w * dpr; c.height = h * dpr;
    const g = c.getContext("2d")!;
    g.scale(dpr, dpr);
    const x = (i: number) => 4 + (i / Math.max(1, points.length - 1)) * (w - 8), y = (p: number) => h - 14 - p * (h - 28);
    g.strokeStyle = "rgba(233,237,242,0.12)";
    g.beginPath(); g.moveTo(4, y(0) + 0.5); g.lineTo(w - 4, y(0) + 0.5); g.stroke();
    g.strokeStyle = "rgb(200,255,90)"; g.lineWidth = 1.5;
    g.beginPath();
    let on = false;
    points.forEach((p, i) => { if (p === null) return; if (on) g.lineTo(x(i), y(p)); else { g.moveTo(x(i), y(p)); on = true; } });
    g.stroke();
    g.fillStyle = "#8b94a1"; g.font = "11px -apple-system, sans-serif"; g.textBaseline = "top";
    g.fillText(`chance of ${shown(made)} through the pass`, 4, 0);
    g.textBaseline = "bottom";
    g.fillText("layer 0", 4, h); g.textAlign = "right"; g.fillText("output", w - 4, h);
  }
}
