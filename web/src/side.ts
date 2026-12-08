// The panel on the right: what is selected and what can be done to it, a prompt run before and after the edits,
// the edits in force (made here or by a connected agent), and the prompt that connects an agent.

import { type Edit, type NeuronInfo, type RunResult, type State, onBusy, onState, tool } from "./api";
import { formatValue } from "./overlay";
import type { Target } from "./targets";

const $ = <T extends HTMLElement>(sel: string, root: ParentNode = document) => root.querySelector(sel) as T;
const escape = (s: string) => s.replace(/[&<>"]/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[ch]!);
const shown = (t: string) => escape(t.replace(/\n/g, "↵"));
const pct = (p: number) => (p >= 0.0995 ? `${(p * 100).toFixed(0)}%` : p >= 0.001 ? `${(p * 100).toFixed(1)}%` : "<0.1%");

export class Side {
  private targets: Target[] = [];
  private lastRun: { prompt: string; tokens: number } | null = null;
  private editsKey = "";
  private running: Promise<void> | null = null;
  private rerun = false;
  onEdited: () => void = () => {};

  constructor() {
    const root = $("#side");
    $("#connect").addEventListener("click", () => { $("#agent").hidden = !$("#agent").hidden; });
    $("#agent-copy").addEventListener("click", () => this.copy());
    $("#run").addEventListener("click", () => this.run());
    $<HTMLTextAreaElement>("#prompt").addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); this.run(); }
    });
    $("#undo").addEventListener("click", () => this.act(() => tool("undo")));
    $("#export").addEventListener("click", async () => {
      const out = $("#exported");
      try {
        const r = await tool<{ folder: string }>("export");
        out.textContent = `Saved to ${r.folder}`;
      } catch (err) { out.textContent = (err as Error).message; }
    });
    onState((s) => this.state(s));
    onBusy((n) => root.classList.toggle("busy", n > 0));
  }

  /* ---------- agents ---------- */

  /** The text a user pastes into Claude Code, Codex or agy: where Loupe is, and where its guide is. */
  private prompt(model: string): string {
    return `Loupe is running at ${location.origin} with ${model} open, and I'm watching it in my browser. ` +
      `Read ${location.origin}/agent.md with curl and follow it to inspect and edit the model through Loupe's HTTP API. ` +
      `Then tell me you're connected and wait for my request.`;
  }

  private async copy(): Promise<void> {
    const text = $("#agent-prompt").textContent ?? "", done = $("#agent-copy");
    try {
      await navigator.clipboard.writeText(text);
      done.textContent = "Copied";
    } catch {
      getSelection()?.selectAllChildren($("#agent-prompt"));
      done.textContent = "Press ⌘C";
    }
    setTimeout(() => { done.textContent = "Copy"; }, 1500);
  }

  /* ---------- selection ---------- */

  select(targets: Target[], value?: number): void {
    this.targets = targets;
    const box = $("#selection");
    if (!targets.length) {
      box.innerHTML = `<p class="hint">Click the map to select a weight, a neuron or head, a matrix or a layer.</p>`;
      return;
    }
    box.innerHTML = targets.map((t, i) => {
      const input = (v: string) => `<input type="number" step="any" value="${v}" data-i="${i}">`;
      switch (t.kind) {
        case "weight":
          return `<div class="target"><div class="name">weight [${t.row}, ${t.col}]<span>${value === undefined ? "" : formatValue(value)}</span></div>
            <div class="acts">${input("0")}<button data-i="${i}" data-op="set">Set</button><button data-i="${i}" data-op="scale">Scale</button></div></div>`;
        case "neuron":
          return `<div class="target"><div class="name">layer ${t.layer} neuron ${t.index}</div>
            <div class="acts">${input("0")}<button data-i="${i}" data-op="scale">Scale</button><button data-i="${i}" data-op="clamp">Clamp</button>
            <button data-i="${i}" data-op="inspect">Inspect</button></div></div>`;
        case "head":
          return `<div class="target"><div class="name">layer ${t.layer} head ${t.index}</div>
            <div class="acts">${input("0")}<button data-i="${i}" data-op="scale">Scale</button><button data-i="${i}" data-op="clamp">Clamp</button></div></div>`;
        case "tensor":
          return `<div class="target"><div class="name">${escape(t.label.replace(/^model\./, ""))}<span>${t.rows === 1 ? t.cols : `${t.rows} × ${t.cols}`}</span></div>
            <div class="acts">${input("1")}<button data-i="${i}" data-op="scale">Scale</button><button data-i="${i}" data-op="add">Add</button></div></div>`;
        case "layer":
          return `<div class="target"><div class="name">layer ${t.layer}</div>
            <div class="acts"><button data-i="${i}" data-op="skip">Skip</button></div></div>`;
      }
    }).join("");
    box.querySelectorAll<HTMLButtonElement>("button").forEach((b) => b.addEventListener("click", () => {
      const t = this.targets[Number(b.dataset.i)];
      const v = Number($<HTMLInputElement>(`input[data-i="${b.dataset.i}"]`, box)?.value ?? 0);
      this.apply(t, b.dataset.op!, v);
    }));
  }

  /** A neuron's card under its selection row: what it writes, and where it fired on the latest prompt. */
  async inspect(layer: number, index: number): Promise<void> {
    const card = document.createElement("div");
    card.className = "neuron";
    card.innerHTML = `<p class="hint">Reading neuron…</p>`;
    $("#selection").append(card);
    try {
      const n = await tool<NeuronInfo>("neuron_info", { layer, neuron: index });
      const words = (xs: [string, number][]) => xs.map(([w]) => `<b>${shown(w)}</b>`).join("");
      const top = Math.max(...(n.acts ?? [0]).map(Math.abs), 1e-9);
      const strip = n.tokens && n.acts ? n.tokens.map((t, i) => {
        const a = n.acts![i], k = Math.sqrt(Math.abs(a) / top);
        const rgb = a >= 0 ? "255,143,61" : "69,163,255";
        return `<b title="${a.toFixed(2)}" style="background:rgba(${rgb},${(k * 0.85).toFixed(2)})">${shown(t)}</b>`;
      }).join("") : "";
      card.innerHTML = `
        <span>Raises</span><div class="words">${words(n.promotes)}</div>
        <span>Lowers</span><div class="words">${words(n.suppresses)}</div>
        ${strip ? `<span>Fires on</span><div class="strip">${strip}</div>` : `<p class="hint">Run a prompt to see where it fires.</p>`}
        <div class="norms">‖gate‖ ${n.gate_norm.toFixed(2)} · ‖up‖ ${n.up_norm.toFixed(2)} · ‖down‖ ${n.down_norm.toFixed(2)}</div>`;
    } catch (e) { card.innerHTML = `<p class="error">${escape((e as Error).message)}</p>`; }
  }

  private apply(t: Target, op: string, value: number): void {
    if (op === "inspect" && t.kind === "neuron") { this.inspect(t.layer, t.index); return; }
    this.act(() => {
      switch (t.kind) {
        case "weight": return tool("edit_weights", { tensor: t.tensor, rows: [t.row, t.row + 1], cols: [t.col, t.col + 1], op, value });
        case "neuron": return tool("edit_neurons", { layer: t.layer, neurons: [t.index], op, value });
        case "head": return tool("edit_heads", { layer: t.layer, heads: [t.index], op, value });
        case "tensor": return tool("edit_weights", { tensor: t.tensor, rows: [0, t.rows], cols: [0, t.cols], op, value });
        case "layer": return tool("skip_layers", { layers: [t.layer] });
      }
    });
  }

  /** Make an edit; `state` then reruns the prompt. */
  private async act(f: () => Promise<unknown>): Promise<void> {
    const err = $("#edit-error");
    err.textContent = "";
    try {
      await f();
    } catch (e) { err.textContent = (e as Error).message; }
  }

  /* ---------- prompt ---------- */

  /** Run the prompt; a request made while one is running waits and runs once, with the latest edits. */
  async run(prompt = $<HTMLTextAreaElement>("#prompt").value): Promise<void> {
    if (this.running) { this.rerun = true; return this.running; }
    this.running = this.runOnce(prompt);
    try { await this.running; } finally { this.running = null; }
    if (this.rerun) { this.rerun = false; await this.run(); }
  }

  private async runOnce(prompt: string): Promise<void> {
    if (!prompt.trim()) return;
    const out = $("#output");
    if (!this.lastRun) out.innerHTML = `<p class="hint">Loading the model…</p>`;
    try {
      const r = await tool<RunResult>("run", { prompt, tokens: 32 });
      this.lastRun = { prompt, tokens: 32 };
      this.output(r);
      this.onEdited();
    } catch (e) { out.innerHTML = `<p class="error">${escape((e as Error).message)}</p>`; }
  }

  private output(r: RunResult): void {
    const top = Math.max(...r.rows.flatMap((x) => [x.before, x.after]), 1e-9);
    const same = r.before === r.after;
    $("#output").innerHTML = `
      <div class="next"><span>Next token</span><span class="kl">KL ${r.kl < 1e-4 ? "0" : r.kl.toFixed(r.kl < 0.1 ? 3 : 2)}</span></div>
      <table class="bars">${r.rows.map((x) => `<tr><td class="tok">${shown(x.token)}</td>
        <td class="bar"><i class="b" style="width:${(x.before / top) * 100}%"></i><i class="a" style="width:${(x.after / top) * 100}%"></i></td>
        <td class="p">${pct(x.after)}</td></tr>`).join("")}</table>
      <div class="cont">${same ? `<div><span>Continuation</span><p>${escape(r.after)}</p></div>` :
        `<div><span>Before</span><p>${escape(r.before)}</p></div><div><span>After</span><p class="after">${escape(r.after)}</p></div>`}</div>`;
  }

  /* ---------- edits ---------- */

  private state(s: State): void {
    const list = $("#edits");
    list.innerHTML = s.edits.length ? s.edits.map((e: Edit) => `<li>${escape(e.label)}</li>`).join("") : `<li class="hint">No edits yet.</li>`;
    $<HTMLButtonElement>("#undo").disabled = !s.edits.length;
    $<HTMLButtonElement>("#export").disabled = !s.edits.length;
    $("#agent-prompt").textContent = this.prompt(s.model);
    // Rerun the prompt whenever the edits change, whether made here or by an agent.
    const key = JSON.stringify(s.edits);
    if (key !== this.editsKey) {
      const first = !this.editsKey;
      this.editsKey = key;
      if (!first && this.lastRun) this.run(this.lastRun.prompt);
    }
    $("#live").textContent = s.live.state === "ready" ? `on ${s.live.device}` : s.live.state === "loading" ? "loading…" : s.live.state === "error" ? `error: ${s.live.error}` : "";
  }
}
