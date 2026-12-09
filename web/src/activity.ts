// What the model did, to light the map: how hard each MLP neuron and attention head fired, how much each part of
// the current layer's matrices carried (|weight × input|), and the residual stream entering and leaving each
// layer. Strength is a heat ramp, the same everywhere on the page; the weights' blue and orange stay for weights.
//
// It comes from the latest prompt an agent ran, or from a stepped pass, lit up to where the pass stands.

import type { Placed } from "./layout";
import { FIRST_NORMS } from "./layout";
import { layerOf } from "./targets";

export interface Packed { shape: number[]; data: string }

export function unpack(p: Packed): Float32Array {
  const text = atob(p.data), bytes = new Uint8Array(text.length);
  for (let i = 0; i < text.length; i++) bytes[i] = text.charCodeAt(i);
  const half = new Uint16Array(bytes.buffer), out = new Float32Array(half.length);
  for (let i = 0; i < half.length; i++) out[i] = HALF[half[i]];
  return out;
}

/** Matplotlib's inferno, sampled at tenths: dark violet for weak, through red and orange, to pale yellow. */
const INFERNO = ["#000004", "#160b39", "#420a68", "#6a176e", "#932667", "#bc3754", "#dd513a", "#f37819", "#fca50a", "#f6d746", "#fcffa4"]
  .map((h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16)));

/** The heat colour of t in 0..1, as [r, g, b]. The ramp's darkest fifth is skipped: it would vanish on the page. */
export function heat(t: number): [number, number, number] {
  const x = (0.2 + 0.8 * Math.min(1, Math.max(0, t))) * 10, i = Math.min(9, Math.floor(x)), f = x - i;
  return [0, 1, 2].map((k) => Math.round(INFERNO[i][k] + (INFERNO[i + 1][k] - INFERNO[i][k]) * f)) as [number, number, number];
}
export const heatCss = (t: number, a = 1) => `rgba(${heat(t).join(",")},${a})`;

/** A log scale from `lo` (0) to `hi` (1): units an order of magnitude apart get clearly different colours. */
interface Scale { lo: number; hi: number }
const quantile = (sorted: Float32Array, q: number) => sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * q))];
function scaleOf(values: Float32Array[], floor: number): Scale {
  // Magnitudes of at most about 16k values, evenly spread: quantiles need no more, and sorting all is slow.
  const n = values.reduce((t, a) => t + a.length, 0), stride = Math.max(1, Math.ceil(n / 16384));
  const mags = new Float32Array(Math.ceil(n / stride));
  let k = 0, i = 0;
  for (const a of values) for (let j = 0; j < a.length; j++, i++) if (i % stride === 0) mags[k++] = Math.abs(a[j]);
  mags.subarray(0, k).sort();
  const lo = Math.max(quantile(mags, floor), 1e-6), hi = quantile(mags, 0.998);
  return { lo, hi: Math.max(hi, lo * 1.5) };
}
const level = (v: number, s: Scale) => Math.min(1, Math.max(0, Math.log(Math.abs(v) / s.lo) / Math.log(s.hi / s.lo)));

/** Where a stepped pass stands: layer `index` in running order (-1 before the first, the layer count after the
 *  last), and how far into it: 0 heads, 1 attention, 2 neurons, 3 the whole layer. */
export interface Step { index: number; sub: number }

/** One pass of a stepped answer, as the server records it (see stepper.py). */
export interface Pass {
  order: number[]; // the layers in running order
  heads: Record<string, Packed>; // by running index
  neurons: Record<string, Packed>;
  attn: Record<string, Packed>;
  resid: Record<string, { in?: Packed; mid?: Packed; out?: Packed }>;
}

/** A layer's flow maps from /api/flow: |W x| summed into cells, [out, in], 0..255. */
export type Flow = Record<string, { path: string; shape: [number, number]; data: string }>;

/** What to paint over one matrix: a grid of heat (rows × cols, row-major, 0..255) laid over the whole tensor. */
export interface HeatMap { key: string; data: Uint8Array; rows: number; cols: number; alpha: number }

const NEURON_ROLES = new Set(["gate", "up", "gate_up", "down"]), HEAD_ROLES = new Set(["q", "o"]);
/** The sub-step at which each matrix of a layer runs: q, k and v read the stream, o writes it, then the MLP. */
const RUNS_AT: Record<string, number> = { o: 1, gate: 2, up: 2, gate_up: 2, down: 3 };
const leaf = (path: string) => path.slice(path.lastIndexOf(".") + 1);

export class Activity {
  private neurons = new Map<number, Float32Array>(); // by layer: its latest run in the pass
  private heads = new Map<number, Float32Array>();
  private resid = new Map<number, { in?: Float32Array; mid?: Float32Array; out?: Float32Array }>();
  private finalOut: Float32Array | null = null;
  private scales: { neurons: Scale; heads: Scale } = { neurons: { lo: 1, hi: 2 }, heads: { lo: 1, hi: 2 } };
  private flow: { layer: number; maps: Flow; id: number } | null = null;
  private current = -1; // the layer shown running, drawn fully; layers already run a little fainter
  private sub = 3; // and how far into it
  private full = { heads: new Map<number, Float32Array>(), neurons: new Map<number, Float32Array>() }; // where the pass stands
  private source = new Map<Float32Array, string>(); // which run of the pass each array is, so a texture is remade only when it changes
  private decoded = new Map<string, Float32Array>(); // by the packed text: each step's record repeats the earlier layers
  private flows = new Map<string, { data: Uint8Array; rows: number; cols: number } | null>(); // the current flow maps, decoded
  private scaled: Step | null = null;
  private ids = 0; // bumped whenever the colour scale or the flow maps change

  /** The latest prompt an agent ran: every layer, nothing current. */
  async load(): Promise<boolean> {
    const get = async (role: string) => (await fetch(`/api/activations?role=${role}`)).json();
    const [n, h] = await Promise.all([get("down"), get("o")]);
    if (!n.layers) return false;
    const split = (r: { paths: string[]; neurons: number } & Packed) => {
      const all = unpack(r), m = new Map<number, Float32Array>();
      r.paths.forEach((p, i) => m.set(layerOf(p), all.subarray(i * r.neurons, (i + 1) * r.neurons)));
      return m;
    };
    this.neurons = split(n);
    this.heads = h.layers ? split(h) : new Map();
    this.resid = new Map();
    this.finalOut = null;
    this.flow = null;
    this.current = -1;
    this.full = { heads: this.heads, neurons: this.neurons };
    this.rescale();
    return true;
  }

  /** A stepped pass up to where it stands. */
  /** Scores per unit (a concept lookup), every layer at once. */
  setUnits(neurons: Map<number, Float32Array>, heads: Map<number, Float32Array>, floors?: [number, number]): void {
    this.neurons = neurons;
    this.heads = heads;
    this.resid = new Map();
    this.finalOut = null;
    this.flow = null;
    this.current = -1;
    this.full = { heads, neurons };
    this.rescale(floors);
  }

  /** A stepped pass as it stood at `step`: the point it is paused at, or an earlier one looked back at. It is
   *  lit only as far as `shown`, an earlier point the step's pulse has reached, but coloured on the scale of `step`.
   *  Sub -1 is a layer's stream read before attention. */
  setPass(pass: Pass, step: Step, shown: Step = step, keep = false): void {
    const indices = (rec: object) => Object.keys(rec).map(Number).sort((a, b) => a - b);
    const decode = (p: Packed, name: string) => {
      let v = this.decoded.get(p.data);
      if (!v) { v = unpack(p); this.decoded.set(p.data, v); this.source.set(v, `${this.ids}:${name}`); }
      return v;
    };
    const upTo = (s: Step) => {
      const ran = (i: number, sub: number) => i < s.index || (i === s.index && sub <= s.sub);
      const byLayer = (rec: Record<string, Packed>, sub: number, name: string) => {
        const m = new Map<number, Float32Array>();
        for (const i of indices(rec)) if (ran(i, sub)) m.set(pass.order[i], decode(rec[String(i)], `${name}${i}`)); // a repeated layer shows its latest run
        return m;
      };
      return { ran, heads: byLayer(pass.heads, 0, "h"), neurons: byLayer(pass.neurons, 2, "n") };
    };
    if (this.scaled !== step) { // a new stop: colours on its scale, and every texture remade once
      this.scaled = step;
      this.ids++;
      this.source = new Map();
      this.decoded = new Map();
      const at = upTo(step);
      this.full = { heads: at.heads, neurons: at.neurons };
      this.scales = { neurons: scaleOf([...at.neurons.values()], 0.75), heads: scaleOf([...at.heads.values()], 0.2) };
    }
    // `keep`: what the pass has not reached yet keeps the light it had (the last token's, while an answer streams).
    const lit = upTo(shown), ran = lit.ran;
    this.heads = keep ? new Map([...this.heads, ...lit.heads]) : lit.heads;
    this.neurons = keep ? new Map([...this.neurons, ...lit.neurons]) : lit.neurons;
    if (!keep) { this.resid = new Map(); this.finalOut = null; }
    for (const i of indices(pass.resid)) {
      const r = pass.resid[String(i)], get = (p: Packed | undefined, sub: number, name: string) => (p && ran(i, sub) ? decode(p, `${name}${i}`) : undefined);
      if (!ran(i, -1)) continue;
      this.resid.set(pass.order[i], { in: get(r.in, -1, "in"), mid: get(r.mid, 1, "mid"), out: get(r.out, 3, "out") });
      if (i === pass.order.length - 1 && r.out && ran(i, 3)) this.finalOut = decode(r.out, `out${i}`);
    }
    this.current = shown.index >= 0 && shown.index < pass.order.length ? pass.order[shown.index] : -1;
    this.sub = shown.sub;
    const layer = step.index >= 0 && step.index < pass.order.length ? pass.order[step.index] : -1;
    if (this.flow && this.flow.layer !== layer) this.flow = null;
  }

  /** The flow maps of the layer the pass stands in (see `setPass`). */
  setFlow(layer: number, maps: Flow): void {
    this.flow = { layer, maps, id: ++this.ids };
  }

  /** `floors`: the quantiles of neurons and heads where the ramp starts; below them nothing is lit. */
  private rescale([n, h]: [number, number] = [0.75, 0.2]): void {
    // Neurons: most fire a little, so the ramp starts at the 75th percentile; heads are few and mostly busy.
    this.scales = { neurons: scaleOf([...this.neurons.values()], n), heads: scaleOf([...this.heads.values()], h) };
    this.scaled = null;
    this.ids++;
    this.source = new Map();
  }

  /** A texture key for values: the same while they and the scale stay, so a pulse remakes only what it lit. */
  private keyOf(v: Float32Array, kind: string): string {
    let k = this.source.get(v);
    if (!k) { k = `${this.ids}:${this.source.size}`; this.source.set(v, k); }
    return `${kind}:${k}`;
  }

  /** The heat to lay over a matrix or norm strip, or null where nothing ran. */
  map(p: Placed): HeatMap | null {
    const role = p.node.role ?? "", layer = layerOf(p.node.path);
    const alpha = this.current < 0 || layer === this.current ? 1 : 0.6;
    if (layer === this.current && this.sub < (RUNS_AT[role] ?? 0)) return null; // this part of the layer has not run yet
    const flow = layer === this.current && this.flow ? this.flowOf(p) : null;
    if (flow) return { key: `flow:${this.flow!.id}`, ...flow, alpha };
    const units = NEURON_ROLES.has(role) ? this.neurons.get(layer) : HEAD_ROLES.has(role) ? this.heads.get(layer) : undefined;
    if (units && p.groups) {
      const scale = NEURON_ROLES.has(role) ? this.scales.neurons : this.scales.heads, n = p.groups.count, key = this.keyOf(units, "units");
      // The bytes are made only when the scene makes a texture, which is when the key changes (gate_up: gate rows, then up).
      const data = () => Uint8Array.from({ length: n }, (_, k) => Math.round(255 * level(units[k % units.length], scale)));
      return p.groups.axis === 0 ? { key, get data() { return data(); }, rows: n, cols: 1, alpha } : { key, get data() { return data(); }, rows: 1, cols: n, alpha };
    }
    if (p.node.kind === "norm") {
      const v = this.streamAt(p);
      if (!v) return null;
      const data = () => { const s = scaleOf([v], 0.5); return Uint8Array.from(v, (x) => Math.round(255 * level(x, s))); };
      return { key: this.keyOf(v, "stream"), get data() { return data(); }, rows: 1, cols: v.length, alpha };
    }
    return null;
  }

  /** A matrix's flow map laid out as the tensor is stored (rows × cols of cells), if its layer's has come. */
  private flowOf(p: Placed): { data: Uint8Array; rows: number; cols: number } | null {
    if (this.flow?.layer !== layerOf(p.node.path)) return null;
    const key = `${this.flow.id}:${p.node.path}`; // decoded once per flow map, not every frame
    if (!this.flows.has(key)) { if (this.flows.size > 64) this.flows.clear(); this.flows.set(key, this.readFlow(p)); }
    return this.flows.get(key)!;
  }

  private readFlow(p: Placed): { data: Uint8Array; rows: number; cols: number } | null {
    const flow = Object.values(this.flow!.maps).find((f) => f.path === p.node.path);
    if (!flow) return null;
    const [o, i] = flow.shape, raw = Uint8Array.from(atob(flow.data), (c) => c.charCodeAt(0));
    if (p.node.in_axis !== 0) return { data: raw, rows: o, cols: i };
    const t = new Uint8Array(raw.length); // GPT-2's Conv1D stores [in, out]
    for (let r = 0; r < o; r++) for (let c = 0; c < i; c++) t[c * o + r] = raw[r * i + c];
    return { data: t, rows: i, cols: o };
  }

  /** Where in a unit's band of a matrix (a head's rows of q, a neuron's column of down) the most signal went,
   *  |W x| largest: the `most` entries of the stream it read or wrote most, each with the cell of the band there
   *  (its middle, in the tensor's rows and columns) and its share of the strongest. Empty before the flow maps come. */
  peaks(p: Placed, unit: number, most: number): { at: [number, number]; w: number }[] {
    const f = this.flowOf(p), g = p.groups;
    if (!f || !g) return [];
    const along = g.axis === 0 ? f.rows : f.cols, n = g.axis === 0 ? p.rows : p.cols, per = n / along; // weights per cell
    const lo = Math.floor((unit * g.size) / per), hi = Math.min(along, Math.max(lo + 1, Math.ceil(((unit + 1) * g.size) / per)));
    // The maps saturate at 255, so single cells tie: places across the band rank by their sum over it.
    const across = g.axis === 0 ? f.cols : f.rows;
    const v = (k: number, j: number) => (g.axis === 0 ? f.data[k * f.cols + j] : f.data[j * f.cols + k]);
    const sums = Array.from({ length: across }, (_, j) => { let s = 0; for (let k = lo; k < hi; k++) s += v(k, j); return s; });
    const order = Array.from(sums.keys()).sort((a, b) => sums[b] - sums[a]).slice(0, most), top = sums[order[0]] || 1;
    return order.filter((j) => sums[j] > 0).map((j) => {
      let kBest = lo;
      for (let k = lo; k < hi; k++) if (v(k, j) > v(kBest, j)) kBest = k;
      const at = g.axis === 0 ? [kBest, j] : [j, kBest];
      return { at: [((at[0] + 0.5) * p.rows) / f.rows, ((at[1] + 0.5) * p.cols) / f.cols], w: sums[j] / top };
    });
  }

  /** The largest entry of the stream a norm reads, by its index, or null where none has run. */
  streamPeak(p: Placed): number | null {
    const v = this.streamAt(p);
    if (!v) return null;
    let best = 0;
    for (let k = 1; k < v.length; k++) if (Math.abs(v[k]) > Math.abs(v[best])) best = k;
    return best;
  }

  /** The residual stream a norm reads: a layer's input before attention, its middle before the MLP, and the
   *  last layer's output at the final norm. */
  private streamAt(p: Placed): Float32Array | null {
    const layer = layerOf(p.node.path);
    if (layer < 0) return /(^|\.)(norm|ln_f|final_layernorm|final_layer_norm)$/.test(p.node.path) ? this.finalOut : null;
    const r = this.resid.get(layer), name = leaf(p.node.path);
    if (!r || /q_norm|k_norm/.test(name)) return null;
    return (FIRST_NORMS.has(name) ? r.in : r.mid) ?? null;
  }

  /** A unit's value and its rank among its layer's units, for the hover card. */
  about(p: Placed, i: number): { value: number; rank: number; count: number; unit: string; t: number } | null {
    const role = p.node.role ?? "", layer = layerOf(p.node.path);
    const units = NEURON_ROLES.has(role) ? this.neurons.get(layer) : HEAD_ROLES.has(role) ? this.heads.get(layer) : undefined;
    if (!units) return null;
    const v = units[i % units.length];
    let rank = 1;
    for (const x of units) if (Math.abs(x) > Math.abs(v)) rank++;
    const neuron = NEURON_ROLES.has(role);
    return { value: v, rank, count: units.length, unit: neuron ? "neuron" : "head", t: level(v, neuron ? this.scales.neurons : this.scales.heads) };
  }

  /** A layer's heads and neurons where the pass stands, where they have run (lit or not yet). */
  units(layer: number): { heads?: Float32Array; neurons?: Float32Array } {
    return { heads: this.full.heads.get(layer), neurons: this.full.neurons.get(layer) };
  }

  /** Every layer's neurons, in layer order, for the neuron view. */
  neuronRows(): { names: string[]; rows: Float32Array[] } {
    const layers = [...this.neurons.keys()].sort((x, y) => x - y);
    return { names: layers.map(String), rows: layers.map((l) => this.neurons.get(l)!) };
  }

  /** How much a layer changed the stream, relative to its size: its attention's and its MLP's writes. */
  writes(layer: number): { attention: number; mlp: number } | null {
    const r = this.resid.get(layer);
    if (!r?.in || !r.mid) return null;
    const norm = (a: Float32Array) => Math.sqrt(a.reduce((s, x) => s + x * x, 0));
    const diff = (a: Float32Array, b: Float32Array) => Math.sqrt(a.reduce((s, x, k) => s + (x - b[k]) ** 2, 0));
    return { attention: diff(r.mid, r.in) / (norm(r.in) || 1), mlp: r.out ? diff(r.out, r.mid) / (norm(r.mid) || 1) : 0 };
  }
}

/** Every float16 bit pattern as a number, for decoding. */
const HALF = Float32Array.from({ length: 65536 }, (_, h) => halfToFloat(h));

export function halfToFloat(h: number): number {
  const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
  if (e === 0) return s * 2 ** -14 * (f / 1024);
  if (e === 31) return f ? NaN : s * Infinity;
  return s * 2 ** (e - 15) * (1 + f / 1024);
}
