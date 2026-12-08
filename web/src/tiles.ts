// Weight tiles from the server, kept as GPU textures. Each texel holds (mean, rms) of the weights it covers.

import * as THREE from "three";
import { TILE } from "./types";

export interface Tile {
  born: number; // when it arrived, to fade it in
  tex: THREE.DataTexture;
  data: Uint16Array | null; // half floats, row-major, two channels; kept only at level 0, where values are read
  h: number; // texels filled: tiles at a tensor's edge hold only the part the tensor covers
  w: number;
  used: number;
}

export interface Want {
  tensor: string;
  level: number;
  y: number;
  x: number;
  priority: number; // smaller first
}

// A tensor's version goes up with every edit to it, so its tiles are fetched again; until they arrive, the
// previous version's tiles stay on screen.
export const tileKey = (tensor: string, level: number, y: number, x: number, version = 0) => `${tensor}@${version}|${level}|${y}|${x}`;

const f32 = new Float32Array(1), u32 = new Uint32Array(f32.buffer);
export function halfToFloat(h: number): number {
  const s = (h & 0x8000) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff;
  if (e === 0) return (s ? -1 : 1) * m * 2 ** -24;
  if (e === 31) return m ? NaN : s ? -Infinity : Infinity;
  u32[0] = s | ((e + 112) << 23) | (m << 13);
  return f32[0];
}

export class Tiles {
  private cache = new Map<string, Tile>();
  private inflight = new Set<string>(); // keys being fetched
  private batches = 0;
  private retryAt = new Map<string, number>();
  private missing: Want[] = []; // what the latest frame lacks
  private queue: Want[] = []; // what the server says is ready, to fetch
  private asking = false;
  private timer = 0;
  private versions = new Map<string, number>();
  readonly rms = new Map<string, number>(); // typical weight size per tensor, from its first tile (the coarsest)
  frame = 0;
  onLoad: () => void = () => {};

  private texels = 0;

  // Texels kept: a full screen at the finest detail drawn is about 100 full tiles, and fades draw their parents.
  constructor(private capacity = 320 * TILE * TILE, private parallel = 4) {}

  version(tensor: string): number { return this.versions.get(tensor) ?? 0; }

  setVersions(v: Record<string, number>): void {
    for (const [t, n] of Object.entries(v)) this.versions.set(t, n);
  }

  key(tensor: string, level: number, y: number, x: number): string {
    return tileKey(tensor, level, y, x, this.version(tensor));
  }

  /** The newest tile here for a place, and whether it is the current version. */
  find(tensor: string, level: number, y: number, x: number): { key: string; tile: Tile; fresh: boolean } | null {
    for (let v = this.version(tensor); v >= 0; v--) {
      const key = tileKey(tensor, level, y, x, v), tile = this.get(key);
      if (tile) return { key, tile, fresh: v === this.version(tensor) };
    }
    return null;
  }

  get(key: string): Tile | undefined {
    const t = this.cache.get(key);
    if (t) t.used = this.frame;
    return t;
  }

  /** Note the tiles a frame is missing, nearest the centre first; stop fetching what is no longer wanted. */
  want(list: Want[]): void {
    const now = performance.now(), keep = new Set<string>();
    this.missing = list.filter((w) => {
      const key = this.key(w.tensor, w.level, w.y, w.x);
      if (this.cache.has(key) || (this.retryAt.get(key) ?? 0) > now) return false;
      keep.add(key);
      return true;
    }).sort((a, b) => a.priority - b.priority);
    this.queue = this.queue.filter((w) => keep.has(this.key(w.tensor, w.level, w.y, w.x)));
    if (this.missing.length && !this.timer && !this.asking) this.timer = setTimeout(() => this.ask(), 100);
  }

  /** Tell the server every missing tile in one request; it starts making them and says which are ready, and
   *  those are fetched. Asked again while any are missing, which also keeps the server's jobs alive. */
  private async ask(): Promise<void> {
    this.timer = 0;
    const items = this.missing.filter((w) => !this.cache.has(this.key(w.tensor, w.level, w.y, w.x))).slice(0, 5000);
    if (!items.length) return;
    this.asking = true;
    try {
      const r = await fetch("/api/want", { method: "POST", headers: { "content-type": "application/json" },
        body: JSON.stringify(items.map((w) => [w.tensor, w.level, w.y, w.x, Math.round(w.priority)])) });
      if (r.ok) this.queue = ((await r.json()) as number[]).map((i) => items[i]);
      this.pump();
    } catch { /* server restarting */ }
    this.asking = false;
    if (this.missing.length) this.timer = setTimeout(() => this.ask(), 500);
  }

  /** Fetch ready tiles in batches, a few batches at a time. */
  private pump(): void {
    while (this.batches < this.parallel && this.queue.length) {
      const batch: { w: Want; key: string }[] = [];
      while (batch.length < 128 && this.queue.length) {
        const w = this.queue.shift()!, key = this.key(w.tensor, w.level, w.y, w.x);
        if (!this.inflight.has(key) && !this.cache.has(key)) batch.push({ w, key });
      }
      if (!batch.length) break;
      batch.forEach((b) => this.inflight.add(b.key));
      this.batches++;
      this.fetch(batch).finally(() => {
        batch.forEach((b) => this.inflight.delete(b.key));
        this.batches--;
        this.pump();
      });
    }
  }

  private async fetch(batch: { w: Want; key: string }[]): Promise<void> {
    try {
      const r = await fetch("/api/tiles", { method: "POST", headers: { "content-type": "application/json" },
        body: JSON.stringify(batch.map(({ w }) => [w.tensor, w.level, w.y, w.x])) });
      if (!r.ok) throw new Error(String(r.status));
      // A uint32 header length, a JSON list of each tile's [h, w] (null if not ready), then their texels.
      const buf = await r.arrayBuffer();
      const n = new DataView(buf).getUint32(0, true);
      const sizes: ([number, number] | null)[] = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, n)));
      let at = 4 + n;
      sizes.forEach((size, i) => {
        if (!size) return; // no longer ready (an edit since): the next ask covers it
        const [th, tw] = size, { w, key } = batch[i];
        const data = new Uint16Array(buf.slice(at, at + th * tw * 4));
        at += th * tw * 4;
        const tex = new THREE.DataTexture(data, tw, th, THREE.RGFormat, THREE.HalfFloatType);
        tex.minFilter = tex.magFilter = THREE.NearestFilter;
        tex.generateMipmaps = false;
        tex.needsUpdate = true;
        // Once on the GPU, a coarse tile's bytes are not needed in the page; letting them go halves its memory.
        if (w.level > 0) tex.onUpdate = () => { (tex.image as { data: Uint16Array | null }).data = null; };
        this.cache.set(key, { tex, data: w.level === 0 ? data : null, h: th, w: tw, used: this.frame, born: performance.now() });
        this.texels += th * tw;
        if (!this.rms.has(w.tensor)) this.rms.set(w.tensor, rootMeanSquare(data));
      });
      this.evict();
      this.onLoad();
    } catch {
      const later = performance.now() + 4000;
      batch.forEach((b) => this.retryAt.set(b.key, later));
    }
  }

  private evict(): void {
    if (this.texels <= this.capacity) return;
    const old = [...this.cache.entries()].filter(([, t]) => t.used < this.frame).sort((a, b) => a[1].used - b[1].used);
    for (const [key, t] of old) {
      if (this.texels <= this.capacity * 0.9) break;
      t.tex.dispose();
      this.cache.delete(key);
      this.texels -= t.h * t.w;
    }
  }

  /** The value of one weight, if its level-0 tile is here. */
  value(tensor: string, row: number, col: number): number | undefined {
    const t = this.find(tensor, 0, Math.floor(row / TILE), Math.floor(col / TILE))?.tile;
    if (!t?.data) return undefined;
    return halfToFloat(t.data[((row % TILE) * t.w + (col % TILE)) * 2]);
  }
}

function rootMeanSquare(data: Uint16Array): number {
  let sum = 0, n = 0;
  for (let i = 1; i < data.length; i += 2) {
    const r = halfToFloat(data[i]);
    if (r >= 0) { sum += r * r; n++; }
  }
  return n ? Math.sqrt(sum / n) || 1 : 1;
}
