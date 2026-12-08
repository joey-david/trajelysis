// The neuron view: every MLP neuron of every layer, one row per layer, coloured by its output at the last token
// of the latest prompt. Columns are binned to the screen; each bin shows its strongest neuron.

const $ = <T extends HTMLElement>(sel: string) => document.querySelector(sel) as T;

export class NeuronView {
  private acts: Float32Array | null = null;
  private layers = 0;
  private neurons = 0;
  private scale = 1;
  private canvas = $<HTMLCanvasElement>("#neuron-map");
  private hint = $("#neurons .hint");
  onPick: (layer: number, neuron: number) => void = () => {};

  constructor() {
    this.canvas.addEventListener("pointermove", (e) => this.hover(e));
    this.canvas.addEventListener("pointerleave", () => { $("#neuron-tip").hidden = true; });
    this.canvas.addEventListener("click", (e) => {
      const at = this.at(e);
      if (at) this.onPick(at.layer, at.neuron);
    });
    addEventListener("resize", () => this.draw());
  }

  get open(): boolean { return !$("#neurons").hidden; }

  show(on: boolean): void {
    $("#neurons").hidden = !on;
    if (on) this.load();
  }

  /** Fetch the latest run's activations (float16, layers × neurons) and redraw. */
  async load(): Promise<void> {
    const r = await (await fetch("/api/activations")).json();
    if (!r.layers) {
      this.acts = null;
      this.hint.hidden = false;
      this.draw();
      return;
    }
    const half = new Uint16Array(Uint8Array.from(atob(r.data), (c) => c.charCodeAt(0)).buffer);
    this.acts = Float32Array.from(half, halfToFloat);
    this.layers = r.layers;
    this.neurons = r.neurons;
    // Colour scale: the 99.5th percentile of |activation|, so a few huge neurons don't wash out the rest.
    const mags = Float32Array.from(this.acts, Math.abs).sort();
    this.scale = mags[Math.floor(mags.length * 0.995)] || 1;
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
        const k = Math.min(1, Math.sqrt(Math.abs(v) / this.scale));
        // Same hues as the weight map: warm for positive, cool for negative, on the dark ground.
        const [r, g, bl] = v >= 0 ? [255, 143, 61] : [69, 163, 255];
        const o = (l * bins + b) * 4;
        img.data[o] = 16 + (r - 16) * k;
        img.data[o + 1] = 18 + (g - 18) * k;
        img.data[o + 2] = 22 + (bl - 22) * k;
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
    if (box.childElementCount === this.layers) return;
    box.innerHTML = Array.from({ length: this.layers }, (_, l) => `<span>${l}</span>`).join("");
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
    tip.textContent = `layer ${at.layer} neuron ${at.neuron}  ${at.value.toFixed(2)}`;
    tip.hidden = false;
    tip.style.left = `${e.clientX + 14}px`;
    tip.style.top = `${e.clientY + 14}px`;
  }
}

function halfToFloat(h: number): number {
  const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
  if (e === 0) return s * 2 ** -14 * (f / 1024);
  if (e === 31) return f ? NaN : s * Infinity;
  return s * 2 ** (e - 15) * (1 + f / 1024);
}
