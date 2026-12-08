// Weight tiles from the server, kept as GPU textures. Each texel holds (mean, rms) of the weights it covers.

import * as THREE from "three";
import { TILE } from "./types";

export interface Tile {
  born: number; // when it arrived, to fade it in
  tex: THREE.DataTexture;
  data: Uint16Array; // half floats, row-major, two channels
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
  private inflight = new Map<string, AbortController>();
  private retryAt = new Map<string, number>();
  private queue: Want[] = [];
  private versions = new Map<string, number>();
  readonly rms = new Map<string, number>(); // typical weight size per tensor, from its first tile (the coarsest)
  frame = 0;
  onLoad: () => void = () => {};

  constructor(private capacity = 900, private parallel = 8) {}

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

  /** Ask for the tiles a frame is missing, nearest the centre first; stop fetching what is no longer wanted. */
  want(list: Want[]): void {
    const now = performance.now();
    this.queue = list.filter((w) => !this.cache.has(this.key(w.tensor, w.level, w.y, w.x)) && (this.retryAt.get(this.key(w.tensor, w.level, w.y, w.x)) ?? 0) <= now)
      .sort((a, b) => a.priority - b.priority);
    const keep = new Set(this.queue.map((w) => this.key(w.tensor, w.level, w.y, w.x)));
    for (const [key, ctl] of this.inflight) if (!keep.has(key)) { ctl.abort(); this.inflight.delete(key); }
    this.pump();
  }

  private pump(): void {
    while (this.inflight.size < this.parallel && this.queue.length) {
      const w = this.queue.shift()!;
      const key = this.key(w.tensor, w.level, w.y, w.x);
      if (this.inflight.has(key)) continue;
      const ctl = new AbortController();
      this.inflight.set(key, ctl);
      this.fetch(w, key, ctl.signal).finally(() => { this.inflight.delete(key); this.pump(); });
    }
  }

  private async fetch(w: Want, key: string, signal: AbortSignal): Promise<void> {
    try {
      const r = await fetch(`/api/tile?t=${encodeURIComponent(w.tensor)}&l=${w.level}&y=${w.y}&x=${w.x}&v=${this.version(w.tensor)}&p=${Math.round(w.priority)}`, { signal });
      if (r.status === 202) { // still being prepared: ask again shortly
        this.retryAt.set(key, performance.now() + 800);
        setTimeout(() => this.onLoad(), 850);
        return;
      }
      if (!r.ok) throw new Error(String(r.status));
      const data = new Uint16Array(await r.arrayBuffer());
      const tex = new THREE.DataTexture(data, TILE, TILE, THREE.RGFormat, THREE.HalfFloatType);
      tex.minFilter = tex.magFilter = THREE.NearestFilter;
      tex.generateMipmaps = false;
      tex.needsUpdate = true;
      this.cache.set(key, { tex, data, used: this.frame, born: performance.now() });
      if (!this.rms.has(w.tensor)) this.rms.set(w.tensor, rootMeanSquare(data));
      this.evict();
      this.onLoad();
    } catch (err) {
      if ((err as Error).name !== "AbortError") this.retryAt.set(key, performance.now() + 4000);
    }
  }

  private evict(): void {
    if (this.cache.size <= this.capacity) return;
    const old = [...this.cache.entries()].filter(([, t]) => t.used < this.frame).sort((a, b) => a[1].used - b[1].used);
    for (const [key, t] of old.slice(0, this.cache.size - this.capacity)) {
      t.tex.dispose();
      this.cache.delete(key);
    }
  }

  /** The value of one weight, if its level-0 tile is here. */
  value(tensor: string, row: number, col: number): number | undefined {
    const t = this.find(tensor, 0, Math.floor(row / TILE), Math.floor(col / TILE))?.tile;
    if (!t) return undefined;
    return halfToFloat(t.data[((row % TILE) * TILE + (col % TILE)) * 2]);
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
