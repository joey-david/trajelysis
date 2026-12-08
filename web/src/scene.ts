// Drawing the weights with three.js. Each tensor's tile pyramid is walked from its coarsest tile down: a tile
// is split where its texels would cover more than about 1.5 screen pixels, and drawn where they would not. A
// tile still loading is stood in for by the nearest coarser tile that is here. The same walk serves the flat
// map and the tower, since it only asks how far each tile is from the camera.

import * as THREE from "three";
import { type Layout, type Piece, type Placed, regionRect } from "./layout";
import type { Space } from "./space";
import { type Tile, type Tiles, type Want, tileKey } from "./tiles";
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
  uniform vec4 uvRect;
  uniform float transposed;
  uniform float ref;
  uniform float level;
  varying vec2 vUv;
  const vec3 bg = vec3(0.063, 0.071, 0.086);
  const vec3 neutral = vec3(0.80, 0.83, 0.87);
  const vec3 warm = vec3(1.0, 0.56, 0.24);
  const vec3 cool = vec3(0.27, 0.64, 1.0);
  void main() {
    vec2 d = vec2(vUv.x, 1.0 - vUv.y);            // across, down
    vec2 cr = transposed > 0.5 ? d.yx : d;          // (column, row) fractions within the quad
    vec2 t = vec2(mix(uvRect.x, uvRect.z, cr.x), mix(uvRect.y, uvRect.w, cr.y));
    vec2 mr = texture2D(tex, t).rg;
    if (mr.y < 0.0) discard;                        // outside the tensor
    float gain = min(1.1, 0.3 * pow(1.45, level));
    float lum = clamp(0.5 + gain * log2(max(mr.y, 1e-12) / ref), 0.03, 1.0);
    float coherence = clamp(abs(mr.x) / max(mr.y, 1e-12), 0.0, 1.0);
    vec3 hue = mix(neutral, mr.x >= 0.0 ? warm : cool, coherence);
    gl_FragColor = vec4(mix(bg, hue, lum), 1.0);
  }`;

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

  constructor(canvas: HTMLCanvasElement, private layout: Layout, private tiles: Tiles) {
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: false, powerPreference: "high-performance" });
    this.renderer.setClearColor(0x101216);
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  }

  resize(w: number, h: number): void {
    this.renderer.setSize(w, h, false);
  }

  /** Decide which tiles are drawn, ask for missing ones, and render. */
  draw(space: Space): void {
    this.frame++;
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
    const key = tileKey(p.tensor, level, ty, tx);
    const tile = this.tiles.get(key);
    const src = tile ? { key, tile, level, ty, tx } : fallback;
    const dist = Math.max(this.box.distanceToPoint(cam.position), 1e-9);
    const finer = level > 0 && (2 ** level * this.focal) / dist > 1.5; // a texel is 2^level weights wide
    // Ask for tiles that will be drawn, and for coarse ones while nothing at all covers this region.
    if (!tile && (!finer || !src)) this.want.push({ tensor: p.tensor, level, y: ty, x: tx, priority: -level * 1e12 + dist });
    if (finer) {
      for (const [dy, dx] of CHILDREN) this.visit(cam, o, p, piece, index, level - 1, 2 * ty + dy, 2 * tx + dx, src);
    } else if (src) {
      this.quad(p, index, rect, [r0, r1, c0, c1], src, o);
    }
  }

  /** Draw rows r0..r1, columns c0..c1 of a piece with a source tile's texture. */
  private quad(p: Placed, index: number, [x, y, w, h]: number[], [r0, r1, c0, c1]: number[], src: Source, o: number[]): void {
    const key = `${src.key}>${index}:${r0},${r1},${c0},${c1}`;
    let q = this.quads.get(key);
    if (!q) {
      const span = TILE * 2 ** src.level, y0 = src.ty * span, x0 = src.tx * span;
      const material = new THREE.ShaderMaterial({
        vertexShader, fragmentShader, side: THREE.DoubleSide,
        uniforms: {
          tex: { value: src.tile.tex },
          uvRect: { value: new THREE.Vector4((c0 - x0) / span, (r0 - y0) / span, (c1 - x0) / span, (r1 - y0) / span) },
          transposed: { value: p.transpose ? 1 : 0 },
          ref: { value: 1 },
          level: { value: src.level },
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
  }
}
