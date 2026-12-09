// Drawing the weights with three.js. Each tensor's tile pyramid is walked from its coarsest tile down: a tile
// is split where its texels would cover more than about 1.5 screen pixels, and drawn where they would not. A
// tile still loading is stood in for by the nearest coarser tile that is here. The same walk serves the flat
// map and the tower, since it only asks how far each tile is from the camera.
//
// Each tile is cross-faded with its parent: just after a split it looks exactly like the parent did, and it
// becomes itself as its texels grow from 0.75 to 1.5 pixels, when it splits in turn. So zooming never pops.

import * as THREE from "three";
import { type Activity, type HeatMap, heat } from "./activity";
import { type Layout, type Piece, type Placed, regionRect } from "./layout";
import type { Space } from "./space";
import type { Tile, Tiles, Want } from "./tiles";
import { TILE, topLevel } from "./types";

const vertexShader = /* glsl */ `
  varying vec2 vUv;
  void main() { vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`;

// Hue carries the sign, brightness the magnitude. A texel at level 0 is one weight, so mean = value and
// rms = |value| and the colour is fully warm or cool; coarser texels average many weights whose signs mostly
// cancel, so they fade towards neutral and show only how large the weights are there.
// Brightness is the texel's rms against the tensor's, in octaves. Coarse texels average more weights and vary
// less, so their contrast is raised to keep real structure (outlier channels, heads, rare tokens) visible.
const fragmentShader = /* glsl */ `
  uniform sampler2D tex;
  uniform sampler2D parentTex;
  uniform vec4 uvRect;
  uniform vec4 parentRect;
  uniform float transposed;
  uniform float ref;
  uniform float level;
  uniform float fade; // 1: look like the parent, 0: like this tile
  uniform float dim;  // pushed back towards the ground while activity is shown over the weights
  varying vec2 vUv;
  const vec3 bg = vec3(0.063, 0.071, 0.086);
  const vec3 neutral = vec3(0.80, 0.83, 0.87);
  const vec3 warm = vec3(1.0, 0.56, 0.24);
  const vec3 cool = vec3(0.27, 0.64, 1.0);
  vec3 colour(vec2 mr, float lvl) {
    float gain = min(1.1, 0.3 * pow(1.45, lvl));
    float lum = clamp(0.5 + gain * log2(max(mr.y, 1e-12) / ref), 0.03, 1.0);
    float coherence = clamp(abs(mr.x) / max(mr.y, 1e-12), 0.0, 1.0);
    vec3 hue = mix(neutral, mr.x >= 0.0 ? warm : cool, coherence);
    return mix(bg, hue, lum);
  }
  void main() {
    vec2 d = vec2(vUv.x, 1.0 - vUv.y);            // across, down
    vec2 cr = transposed > 0.5 ? d.yx : d;          // (column, row) fractions within the quad
    vec2 mr = texture2D(tex, vec2(mix(uvRect.x, uvRect.z, cr.x), mix(uvRect.y, uvRect.w, cr.y))).rg;
    if (mr.y < 0.0) discard;                        // outside the tensor
    vec3 c = colour(mr, level);
    if (fade > 0.0) {
      vec2 pr = texture2D(parentTex, vec2(mix(parentRect.x, parentRect.z, cr.x), mix(parentRect.y, parentRect.w, cr.y))).rg;
      if (pr.y >= 0.0) c = mix(c, colour(pr, level + 1.0), fade);
    }
    gl_FragColor = vec4(mix(c, bg, dim), 1.0);
  }`;

// Activity over the weights: a grid of strengths (0..1) stretched over the whole tensor, coloured by the heat ramp
// and more opaque the stronger it is. Its mipmaps keep each cell's strongest child, so a strong neuron among
// thousands still shows when they share a pixel.
const heatShader = /* glsl */ `
  uniform sampler2D heat;
  uniform sampler2D prev;  // what this matrix showed before the latest step
  uniform float mixT;      // how far the new picture has swept across, from the side the signal comes in
  uniform vec2 sweep;      // that side: (1, 0) from the left, (0, 1) from the top
  uniform sampler2D ramp;
  uniform vec4 uvRect;
  uniform float transposed;
  uniform float alpha;
  varying vec2 vUv;
  void main() {
    vec2 d = vec2(vUv.x, 1.0 - vUv.y);
    vec2 cr = transposed > 0.5 ? d.yx : d;
    vec2 uv = vec2(mix(uvRect.x, uvRect.z, cr.x), mix(uvRect.y, uvRect.w, cr.y));
    // A front crosses the matrix as it computes: behind it the new picture, ahead the old, at it a bright edge.
    float s = dot(d, sweep) / (sweep.x + sweep.y), edge = mixT * 1.25 - 0.1;
    float now = texture2D(heat, uv).r, k = clamp((edge - s) / 0.1, 0.0, 1.0);
    float t = mix(texture2D(prev, uv).r, now, k) + 0.5 * now * exp(-pow((s - edge) / 0.05, 2.0)) * (1.0 - mixT);
    if (t < 0.01) discard;
    gl_FragColor = vec4(texture2D(ramp, vec2(min(t, 1.0), 0.5)).rgb, alpha * min(1.0, 0.3 + 0.7 * t));
  }`;

/** A texture of a heat map whose mipmap levels each blend the maximum and the mean of the level below: one
 *  strong unit among many still shows, but a busy part shows brighter than a quiet one. */
function heatTexture(m: HeatMap): THREE.DataTexture {
  const levels = [{ data: m.data, width: m.cols, height: m.rows }];
  while (levels.at(-1)!.width > 1 || levels.at(-1)!.height > 1) {
    const a = levels.at(-1)!, w = Math.max(1, a.width >> 1), h = Math.max(1, a.height >> 1);
    const top = new Uint8Array(w * h), sum = new Float32Array(w * h), n = new Float32Array(w * h);
    for (let y = 0; y < a.height; y++) {
      const row = Math.min(h - 1, ((y * h) / a.height) | 0) * w;
      for (let x = 0; x < a.width; x++) {
        const o = row + Math.min(w - 1, ((x * w) / a.width) | 0), v = a.data[y * a.width + x];
        if (v > top[o]) top[o] = v;
        sum[o] += v; n[o]++;
      }
    }
    const data = new Uint8Array(w * h);
    for (let o = 0; o < data.length; o++) data[o] = Math.round(0.5 * top[o] + (0.5 * sum[o]) / n[o]);
    levels.push({ data, width: w, height: h });
  }
  const t = new THREE.DataTexture(m.data, m.cols, m.rows, THREE.RedFormat, THREE.UnsignedByteType);
  t.mipmaps = levels as unknown as THREE.DataTexture["mipmaps"];
  t.generateMipmaps = false;
  t.unpackAlignment = 1;
  t.minFilter = THREE.NearestMipmapNearestFilter;
  t.magFilter = THREE.NearestFilter;
  t.needsUpdate = true;
  return t;
}

const FADE = 450; // ms for activity to sweep from one step's picture to the next
const SWEEP_DOWN = new Set(["o", "down"]);

function rampTexture(): THREE.DataTexture {
  const data = new Uint8Array(256 * 4);
  for (let i = 0; i < 256; i++) data.set([...heat(i / 255), 255], i * 4);
  const t = new THREE.DataTexture(data, 256, 1);
  t.magFilter = t.minFilter = THREE.LinearFilter;
  t.needsUpdate = true;
  return t;
}

interface Source {
  key: string;
  tile: Tile;
  level: number;
  ty: number;
  tx: number;
}

interface Quad {
  mesh: THREE.Mesh;
  material: THREE.ShaderMaterial;
  frame: number;
}

const CHILDREN = [[0, 0], [0, 1], [1, 0], [1, 1]];

export class MapScene {
  readonly renderer: THREE.WebGLRenderer;
  private scene = new THREE.Scene();
  private geometry = new THREE.PlaneGeometry(1, 1);
  private quads = new Map<string, Quad>();
  private frame = 0;
  private frustum = new THREE.Frustum();
  private box = new THREE.Box3();
  private matrix = new THREE.Matrix4();
  private want: Want[] = [];
  private focal = 1;
  private heats = new Map<string, { mesh: THREE.Mesh; material: THREE.ShaderMaterial; key: string; frame: number }>();
  private textures = new Map<string, { key: string; texture: THREE.DataTexture; prev: THREE.DataTexture | null; born: number; frame: number }>();
  /** True while activity is fading from one step to the next. */
  animating = false;
  private ramp = rampTexture();
  private blank = heatTexture({ key: "", data: new Uint8Array(1), rows: 1, cols: 1, alpha: 0 }); // nothing lit
  /** What to light over the weights, if anything; the weights then step back. */
  activity: Activity | null = null;

  constructor(canvas: HTMLCanvasElement, private layout: Layout, private tiles: Tiles) {
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: false, powerPreference: "high-performance" });
    this.renderer.setClearColor(0x101216);
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  }

  resize(w: number, h: number): void {
    this.renderer.setSize(w, h, false);
  }

  /** Decide which tiles are drawn, ask for missing ones, and render. */
  /** True while a newly arrived tile is still fading in. */
  fading = false;

  draw(space: Space): void {
    this.frame++;
    this.fading = false;
    this.tiles.frame = this.frame;
    const cam = space.camera;
    cam.updateMatrixWorld();
    this.frustum.setFromProjectionMatrix(this.matrix.multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse));
    this.focal = space.height / 2 / Math.tan((cam.fov * Math.PI) / 360);
    this.want = [];
    for (const p of this.layout.placed) {
      const top = topLevel(p.rows, p.cols), offset = space.offset(p.group);
      p.pieces.forEach((piece, i) => this.visit(cam, offset, p, piece, i, top, 0, 0, null));
    }
    this.heat(space);
    for (const [key, q] of this.quads) {
      if (q.frame !== this.frame) {
        this.scene.remove(q.mesh);
        q.material.dispose();
        this.quads.delete(key);
      }
    }
    this.tiles.want(this.want);
    this.renderer.render(this.scene, cam);
  }

  private visit(cam: THREE.Camera, o: number[], p: Placed, piece: Piece, index: number, level: number, ty: number, tx: number, fallback: Source | null): void {
    const span = TILE * 2 ** level;
    const r0 = Math.max(ty * span, piece.r0), r1 = Math.min((ty + 1) * span, piece.r1);
    const c0 = tx * span, c1 = Math.min((tx + 1) * span, p.cols);
    if (r1 <= r0 || c1 <= c0) return;
    const rect = regionRect(p, piece, r0, r1, c0, c1);
    const [x, y, w, h] = rect;
    this.box.min.set(x + o[0], -(y + h + o[1]), o[2]);
    this.box.max.set(x + w + o[0], -(y + o[1]), o[2]);
    if (!this.frustum.intersectsBox(this.box)) return;
    const found = this.tiles.find(p.tensor, level, ty, tx);
    const src = found ? { key: found.key, tile: found.tile, level, ty, tx } : fallback;
    const dist = Math.max(this.box.distanceToPoint(cam.position), 1e-9);
    const finer = level > 0 && (2 ** level * this.focal) / dist > 1.5; // a texel is 2^level weights wide
    // Ask for tiles that will be drawn and for edited ones; while nothing at all covers this region, also for a
    // preview three levels coarser, which costs an eighth of the reads and arrives first.
    if (!found?.fresh && (!finer || found)) this.want.push({ tensor: p.tensor, level, y: ty, x: tx, priority: -level * 1e12 + dist });
    if (!finer && !src) {
      const up = Math.min(level + 3, topLevel(p.rows, p.cols)), d = up - level;
      if (up > level) this.want.push({ tensor: p.tensor, level: up, y: ty >> d, x: tx >> d, priority: -up * 1e12 + dist });
    }
    if (finer) {
      for (const [dy, dx] of CHILDREN) this.visit(cam, o, p, piece, index, level - 1, 2 * ty + dy, 2 * tx + dx, src);
    } else if (src) {
      const px = (2 ** src.level * this.focal) / dist; // screen pixels per texel of the tile drawn
      const fade = 1 - Math.min(1, Math.max(0, Math.log2(px / 0.75)));
      const hasParent = src.level < topLevel(p.rows, p.cols);
      const up = hasParent ? this.tiles.find(p.tensor, src.level + 1, src.ty >> 1, src.tx >> 1) : null;
      const parent = up?.tile, parentKey = up?.key ?? "";
      if (hasParent && !parent && fade > 0) this.want.push({ tensor: p.tensor, level: src.level + 1, y: src.ty >> 1, x: src.tx >> 1, priority: -(src.level + 1) * 1e12 + dist });
      this.quad(p, index, rect, [r0, r1, c0, c1], src, o, parent ? { key: parentKey, tile: parent, level: src.level + 1, ty: src.ty >> 1, tx: src.tx >> 1 } : null, fade);
    }
  }

  /** Draw rows r0..r1, columns c0..c1 of a piece with a source tile's texture. */
  private quad(p: Placed, index: number, [x, y, w, h]: number[], [r0, r1, c0, c1]: number[], src: Source, o: number[], parent: Source | null, fade: number): void {
    const key = `${src.key}>${index}:${r0},${r1},${c0},${c1}${parent ? "+" : ""}`;
    let q = this.quads.get(key);
    if (!q) {
      // Where rows r0..r1 and columns c0..c1 fall in a tile's texture, which holds only the texels it fills.
      const rect = (t: Source) => {
        const k = 2 ** t.level, y0 = t.ty * TILE * k, x0 = t.tx * TILE * k, h = t.tile.h * k, w = t.tile.w * k;
        return new THREE.Vector4((c0 - x0) / w, (r0 - y0) / h, (c1 - x0) / w, (r1 - y0) / h);
      };
      const material = new THREE.ShaderMaterial({
        vertexShader, fragmentShader, side: THREE.DoubleSide,
        uniforms: {
          tex: { value: src.tile.tex },
          parentTex: { value: (parent ?? src).tile.tex },
          uvRect: { value: rect(src) },
          parentRect: { value: rect(parent ?? src) },
          fade: { value: 0 },
          transposed: { value: p.transpose ? 1 : 0 },
          ref: { value: 1 },
          level: { value: src.level },
          dim: { value: 0 },
        },
      });
      const mesh = new THREE.Mesh(this.geometry, material);
      mesh.scale.set(w, h, 1);
      mesh.frustumCulled = false;
      this.scene.add(mesh);
      q = { mesh, material, frame: this.frame };
      this.quads.set(key, q);
    }
    q.frame = this.frame;
    q.mesh.position.set(x + w / 2 + o[0], -(y + h / 2 + o[1]), o[2]);
    q.material.uniforms.ref.value = this.tiles.rms.get(p.tensor) ?? 1;
    // A tile that just arrived starts out looking like its parent, which was drawn in its place.
    const young = Math.max(0, 1 - (performance.now() - src.tile.born) / 300);
    if (young > 0 && parent) this.fading = true;
    q.material.uniforms.fade.value = parent ? Math.max(fade, young) : 0;
    q.material.uniforms.dim.value = this.activity ? 0.6 : 0;
  }

  /** Lay the activity over every matrix and norm strip that has some. */
  private heat(space: Space): void {
    const a = this.activity;
    this.animating = false;
    if (a) {
      // A new stop remakes many textures; a few dozen a frame keeps frames short, the rest follow on the next ones.
      let made = 0;
      for (const p of this.layout.placed) {
        const m = a.map(p);
        if (!m) continue;
        let tex = this.textures.get(p.tensor);
        if (tex?.key !== m.key && tex && made >= 48) this.animating = true; // its turn comes next frame
        else if (tex?.key !== m.key) {
          made++;
          tex?.prev?.dispose();
          tex = { key: m.key, texture: heatTexture(m), prev: tex?.texture ?? null, born: performance.now(), frame: 0 };
          this.textures.set(p.tensor, tex);
        }
        // Fade from the last step's picture (or from nothing, for a part just lit) to this one.
        const k = Math.min(1, (performance.now() - tex.born) / FADE);
        if (k < 1) this.animating = true;
        else if (tex.prev) { tex.prev.dispose(); tex.prev = null; }
        tex.frame = this.frame;
        const o = space.offset(p.group);
        p.pieces.forEach((piece, i) => {
          const id = `${p.tensor}#${i}`;
          let h = this.heats.get(id);
          if (!h) {
            const material = new THREE.ShaderMaterial({
              vertexShader, fragmentShader: heatShader, side: THREE.DoubleSide, transparent: true, depthWrite: false,
              polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2,
              uniforms: { heat: { value: null }, prev: { value: null }, mixT: { value: 1 }, sweep: { value: new THREE.Vector2(1, 0) }, ramp: { value: this.ramp }, uvRect: { value: new THREE.Vector4() }, transposed: { value: 0 }, alpha: { value: 1 } },
            });
            const mesh = new THREE.Mesh(this.geometry, material);
            mesh.frustumCulled = false;
            mesh.renderOrder = 1;
            this.scene.add(mesh);
            h = { mesh, material, key: "", frame: 0 };
            this.heats.set(id, h);
          }
          const [x, y, w, hh] = regionRect(p, piece, piece.r0, piece.r1, 0, p.cols);
          h.mesh.scale.set(w, hh, 1);
          h.mesh.position.set(x + w / 2 + o[0], -(y + hh / 2 + o[1]), o[2]);
          const u = h.material.uniforms;
          u.heat.value = tex!.texture;
          u.prev.value = tex!.prev ?? this.blank;
          u.mixT.value = k;
          u.sweep.value.set(...(SWEEP_DOWN.has(p.node.role ?? "") ? [0, 1] as const : [1, 0] as const)); // o and down are fed from above
          u.uvRect.value.set(0, piece.r0 / p.rows, 1, piece.r1 / p.rows);
          u.transposed.value = p.transpose ? 1 : 0;
          u.alpha.value = m.alpha;
          h.frame = this.frame;
        });
      }
    }
    for (const [id, h] of this.heats) {
      if (h.frame === this.frame) continue;
      this.scene.remove(h.mesh);
      h.material.dispose();
      this.heats.delete(id);
    }
    for (const [tensor, t] of this.textures) {
      if (t.frame !== this.frame) { t.texture.dispose(); t.prev?.dispose(); this.textures.delete(tensor); }
    }
  }
}
