// The neuron view: every MLP neuron of every layer, one row per layer, coloured by the size of its output at the
// last token of the latest prompt, or of the stepped pass so far. Columns are binned to the screen; each bin
// shows its strongest neuron.

import { halfToFloat, heat } from "./activity";
import { layerOf } from "./targets";

const $ = <T extends HTMLElement>(sel: string) => document.querySelector(sel) as T;

export class NeuronView {
  private acts: Float32Array | null = null;
  private layers = 0;
  private names: string[] = []; // each row's layer number
  private neurons = 0;
  private lo = 1;
  private hi = 2;
  private canvas = $<HTMLCanvasElement>("#neuron-map");
  private hint = $("#neurons .hint");

  constructor() {
    this.canvas.addEventListener("pointermove", (e) => this.hover(e));
    this.canvas.addEventListener("pointerleave", () => { $("#neuron-tip").hidden = true; });
    addEventListener("resize", () => this.draw());
  }

  get open(): boolean { return !$("#neurons").hidden; }

  show(on: boolean): void {
    $("#neurons").hidden = !on;
  }

  /** Fetch the latest run's activations (float16, layers × neurons) and redraw. */
  async load(): Promise<void> {
    const r = await (await fetch("/api/activations")).json();
    if (!r.layers) { this.set([], []); return; }
    const half = new Uint16Array(Uint8Array.from(atob(r.data), (c) => c.charCodeAt(0)).buffer), all = Float32Array.from(half, halfToFloat);
    this.set((r.paths as string[]).map((p) => String(layerOf(p))), (r.paths as string[]).map((_, i) => all.subarray(i * r.neurons, (i + 1) * r.neurons)));
  }

  /** Show these layers' neurons: one row each, named. */
  set(names: string[], rows: Float32Array[]): void {
    if (!rows.length) {
      this.acts = null;
      this.hint.hidden = false;
      this.draw();
      return;
    }
    this.neurons = rows[0].length;
    this.acts = new Float32Array(rows.length * this.neurons);
    rows.forEach((r, i) => this.acts!.set(r, i * this.neurons));
    this.layers = rows.length;
    this.names = names;
    // A log scale from the median |output| (dark) to the 99.8th percentile (brightest), as on the map.
    const mags = Float32Array.from(this.acts, Math.abs).sort();
    this.lo = Math.max(mags[Math.floor(mags.length * 0.5)], 1e-6);
    this.hi = Math.max(mags[Math.floor(mags.length * 0.998)], this.lo * 1.5);
    this.hint.hidden = true;
    this.draw();
  }

  private bins(): number {
    return Math.max(1, Math.min(this.neurons, Math.floor(this.canvas.clientWidth)));
  }

  /** The strongest neuron of bin b in a layer. */
  private strongest(layer: number, b: number, bins: number): number {
    const a = this.acts!, lo = Math.floor((b * this.neurons) / bins), hi = Math.max(lo + 1, Math.floor(((b + 1) * this.neurons) / bins));
    let best = lo;
    for (let i = lo; i < hi; i++) if (Math.abs(a[layer * this.neurons + i]) > Math.abs(a[layer * this.neurons + best])) best = i;
    return best;
  }

  draw(): void {
    const c = this.canvas, dpr = Math.min(devicePixelRatio, 2);
    c.width = Math.round(c.clientWidth * dpr);
    c.height = Math.round(c.clientHeight * dpr);
    const ctx = c.getContext("2d")!;
    ctx.clearRect(0, 0, c.width, c.height);
    if (!this.acts) return;
    const bins = this.bins(), img = ctx.createImageData(bins, this.layers);
    for (let l = 0; l < this.layers; l++) {
      for (let b = 0; b < bins; b++) {
        const v = this.acts[l * this.neurons + this.strongest(l, b, bins)];
        const k = Math.min(1, Math.max(0, Math.log(Math.abs(v) / this.lo) / Math.log(this.hi / this.lo)));
        const [r, g, bl] = heat(k), o = (l * bins + b) * 4; // the page's heat ramp, faded into the ground when weak
        const fade = Math.min(1, k * 3);
        img.data[o] = 16 + (r - 16) * fade;
        img.data[o + 1] = 18 + (g - 18) * fade;
        img.data[o + 2] = 22 + (bl - 22) * fade;
        img.data[o + 3] = 255;
      }
    }
    const tmp = document.createElement("canvas");
    tmp.width = bins;
    tmp.height = this.layers;
    tmp.getContext("2d")!.putImageData(img, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(tmp, 0, 0, c.width, c.height);
    // Thin gaps between layers.
    ctx.fillStyle = "#101216";
    for (let l = 1; l < this.layers; l++) ctx.fillRect(0, Math.round((l * c.height) / this.layers) - dpr / 2, c.width, dpr);
    this.labels();
  }

  private labels(): void {
    const box = $("#neuron-layers");
    box.innerHTML = this.names.map((n) => `<span>${n}</span>`).join("");
  }

  private at(e: PointerEvent | MouseEvent): { layer: number; neuron: number; value: number } | null {
    if (!this.acts) return null;
    const r = this.canvas.getBoundingClientRect(), bins = this.bins();
    const layer = Math.floor(((e.clientY - r.top) / r.height) * this.layers);
    const b = Math.floor(((e.clientX - r.left) / r.width) * bins);
    if (layer < 0 || layer >= this.layers || b < 0 || b >= bins) return null;
    const neuron = this.strongest(layer, b, bins);
    return { layer, neuron, value: this.acts[layer * this.neurons + neuron] };
  }

  private hover(e: PointerEvent): void {
    const tip = $("#neuron-tip"), at = this.at(e);
    if (!at) { tip.hidden = true; return; }
    tip.textContent = `layer ${this.names[at.layer]} neuron ${at.neuron}  ${at.value.toFixed(2)}`;
    tip.hidden = false;
    tip.style.left = `${e.clientX + 14}px`;
    tip.style.top = `${e.clientY + 14}px`;
  }
}
