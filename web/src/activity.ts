// How hard each MLP neuron and attention head fired at the last token of the latest prompt, or so far in a
// stepped pass, to light their lines and bands on the map: a neuron's line through gate, up and down, a head's
// band through q and o.

import type { Placed } from "./layout";
import { layerOf } from "./targets";

interface Values { byLayer: Map<number, Float32Array>; lo: number; hi: number }

export interface Packed { shape: number[]; data: string }

export function unpack(p: Packed): Float32Array {
  const half = new Uint16Array(Uint8Array.from(atob(p.data), (c) => c.charCodeAt(0)).buffer);
  return Float32Array.from(half, halfToFloat);
}

async function fetchValues(role: "down" | "o"): Promise<Values | null> {
  const r = await (await fetch(`/api/activations?role=${role}`)).json();
  if (!r.layers) return null;
  const all = unpack(r);
  const byLayer = new Map<number, Float32Array>();
  (r.paths as string[]).forEach((p, i) => byLayer.set(layerOf(p), all.subarray(i * r.neurons, (i + 1) * r.neurons)));
  return scaled(byLayer, role === "down" ? 0.9 : 0.5);
}

/** Dark up to the `floor` quantile of sizes, full at the 99.5th percentile: typical units stay dark (most neurons
 *  fire a little, so their floor is higher than the heads'), and a few huge ones don't wash out the rest. */
function scaled(byLayer: Map<number, Float32Array>, floor: number): Values | null {
  if (!byLayer.size) return null;
  const all = Float32Array.from([...byLayer.values()].flatMap((a) => Array.from(a)));
  const mags = Float32Array.from(all, Math.abs).sort();
  const lo = mags[Math.floor(mags.length * floor)], hi = mags[Math.floor(mags.length * 0.995)];
  return { byLayer, lo, hi: hi > lo ? hi : lo + 1 };
}

const NEURON_ROLES = new Set(["gate", "up", "gate_up", "down"]), HEAD_ROLES = new Set(["q", "o"]);

/** Where a stepped pass stands: layer `index` in running order (-1 before the first, the layer count after the
 *  last), and how far into it: 0 heads, 1 attention, 2 neurons, 3 the whole layer. */
export interface Step { index: number; sub: number }

/** One pass of a stepped answer, as the server records it (see stepper.py). */
export interface Pass {
  order: number[]; // the layers in running order
  heads: Record<string, Packed>; // by running index
  neurons: Record<string, Packed>;
  attn: Record<string, Packed>;
}

export class Activity {
  private neurons: Values | null = null;
  private heads: Values | null = null;
  private step: Step | null = null;
  private running = new Map<number, number>(); // layer -> its first running index

  async load(): Promise<void> {
    [this.neurons, this.heads] = await Promise.all([fetchValues("down"), fetchValues("o")]);
    this.step = null;
  }

  /** Light a stepped pass up to where it stands: what has run lit, the current part brightest, the rest dark. */
  setPass(pass: Pass, step: Step | null): void {
    const by = (rec: Record<string, Packed>, floor: number) => {
      const m = new Map<number, Float32Array>();
      for (const [i, v] of Object.entries(rec)) if (!m.has(pass.order[Number(i)])) m.set(pass.order[Number(i)], unpack(v));
      return scaled(m, floor);
    };
    this.neurons = by(pass.neurons, 0.9);
    this.heads = by(pass.heads, 0.5);
    this.running = new Map();
    pass.order.forEach((l, i) => { if (!this.running.has(l)) this.running.set(l, i); });
    this.step = step;
  }

  /** Brightness 0..1 of group i of a matrix, or null if the matrix has no recorded activity. */
  level(p: Placed): ((i: number) => number) | null {
    const role = p.node.role ?? "";
    const v = NEURON_ROLES.has(role) ? this.neurons : HEAD_ROLES.has(role) ? this.heads : null;
    const layer = layerOf(p.node.path), a = v?.byLayer.get(layer);
    if (!v || !a) return null;
    let k = 1;
    if (this.step) {
      const at = this.running.get(layer), part = NEURON_ROLES.has(role) ? 2 : 0;
      if (at === undefined || at > this.step.index || (at === this.step.index && part > this.step.sub)) return null;
      if (at < this.step.index) k = 0.45; // already run: dimmer than the part running now
    }
    return (i) => k * Math.min(1, Math.max(0, (Math.abs(a[i % a.length]) - v.lo) / (v.hi - v.lo))); // gate_up: gate rows, then up
  }
}

export function halfToFloat(h: number): number {
  const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
  if (e === 0) return s * 2 ** -14 * (f / 1024);
  if (e === 31) return f ? NaN : s * Infinity;
  return s * 2 ** (e - 15) * (1 + f / 1024);
}
