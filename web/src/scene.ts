// Drawing the map with three.js: every visible piece of every tensor gets its coarsest tile as a backdrop, then
// tiles at the level where one texel is about one screen pixel, falling back to the parent tile while they load.

import * as THREE from "three";
import { type Layout, type Piece, type Placed, pieceSize } from "./layout";
import { type Tiles, type Want, tileKey } from "./tiles";
import { TILE, topLevel } from "./types";
import { type View, overlaps } from "./view";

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

interface Quad {
  mesh: THREE.Mesh;
  material: THREE.ShaderMaterial;
  frame: number;
}

export class MapScene {
  readonly renderer: THREE.WebGLRenderer;
  private scene = new THREE.Scene();
  readonly camera = new THREE.PerspectiveCamera(30, 1, 1, 10);
  private geometry = new THREE.PlaneGeometry(1, 1);
  private quads = new Map<string, Quad>();
  private frame = 0;

  constructor(canvas: HTMLCanvasElement, private layout: Layout, private tiles: Tiles) {
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: false, powerPreference: "high-performance" });
    this.renderer.setClearColor(0x101216);
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  }

  resize(w: number, h: number): void {
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
  }

  /** Decide which tiles are drawn, ask for missing ones, and render. */
  draw(view: View): void {
    this.frame++;
    this.tiles.frame = this.frame;
    const want: Want[] = [];
    const seen = view.visible(0.1);
    for (const p of this.layout.placed) {
      p.pieces.forEach((piece, i) => {
        const [w, h] = pieceSize(p, piece);
        if (overlaps(seen, { x: piece.x, y: piece.y, w, h })) this.piece(p, piece, i, view, want);
      });
    }
    for (const [key, q] of this.quads) {
      if (q.frame !== this.frame) {
        this.scene.remove(q.mesh);
        q.material.dispose();
        this.quads.delete(key);
      }
    }
    this.tiles.want(want);
    this.place(view);
    this.renderer.render(this.scene, this.camera);
  }

  private piece(p: Placed, piece: Piece, index: number, view: View, want: Want[]): void {
    const top = topLevel(p.rows, p.cols);
    const cx = view.cx, cy = view.cy;
    const ask = (level: number, y: number, x: number, bias: number) => {
      // Rough screen distance of the tile from the centre, so the middle of the screen fills in first.
      const span = TILE * 2 ** level;
      const [qx, qy] = this.rect(p, piece, y * span, x * span, span);
      want.push({ tensor: p.tensor, level, y, x, priority: bias + Math.hypot(qx - cx, qy - cy) * view.s });
    };
    // The whole tensor in one coarse tile, always underneath.
    if (!this.show(p, piece, index, top, 0, 0, 0)) ask(top, 0, 0, -1e9);
    // The level where a texel is about one pixel along the more compressed axis.
    const perPixel = 1 / (view.s * (p.rows === 1 ? p.colScale : Math.min(p.rowScale, p.colScale)));
    const level = Math.max(0, Math.min(top, Math.floor(Math.log2(Math.max(perPixel, 1e-9)))));
    if (level >= top) return;
    const span = TILE * 2 ** level;
    const [r0, r1, c0, c1] = this.visibleRange(p, piece, view);
    for (let ty = Math.floor(r0 / span); ty <= Math.floor((r1 - 1) / span); ty++) {
      for (let tx = Math.floor(c0 / span); tx <= Math.floor((c1 - 1) / span); tx++) {
        if (this.show(p, piece, index, level, ty, tx, top - level + 2)) continue;
        ask(level, ty, tx, 0);
        // Meanwhile, the parent tile if it is here.
        if (level + 1 < top) this.show(p, piece, index, level + 1, ty >> 1, tx >> 1, top - level + 1);
      }
    }
  }

  /** The rows and columns of a piece that are on screen. */
  private visibleRange(p: Placed, piece: Piece, view: View): [number, number, number, number] {
    const v = view.visible(0.05);
    const [ax0, ax1] = [(v.x - piece.x), (v.x + v.w - piece.x)];
    const [ay0, ay1] = [(v.y - piece.y), (v.y + v.h - piece.y)];
    const [along0, along1, across0, across1] = p.transpose ? [ax0, ax1, ay0, ay1] : [ay0, ay1, ax0, ax1];
    const r0 = Math.max(piece.r0, piece.r0 + Math.floor(along0 / p.rowScale));
    const r1 = Math.min(piece.r1, piece.r0 + Math.ceil(along1 / p.rowScale));
    const c0 = Math.max(0, Math.floor(across0 / p.colScale)), c1 = Math.min(p.cols, Math.ceil(across1 / p.colScale));
    return [r0, Math.max(r1, r0 + 1), c0, Math.max(c1, c0 + 1)];
  }

  /** Centre on the map of the block of rows and columns starting at (row, col). */
  private rect(p: Placed, piece: Piece, row: number, col: number, span: number): [number, number] {
    const along = (Math.max(row, piece.r0) - piece.r0 + span / 2) * p.rowScale, across = (col + span / 2) * p.colScale;
    return p.transpose ? [piece.x + along, piece.y + across] : [piece.x + across, piece.y + along];
  }

  /** Draw one tile over one piece if its texture is here; false if it is not. */
  private show(p: Placed, piece: Piece, index: number, level: number, ty: number, tx: number, order: number): boolean {
    const key = tileKey(p.tensor, level, ty, tx);
    const tile = this.tiles.get(key);
    if (!tile) return false;
    const quadKey = `${key}#${index}`;
    let q = this.quads.get(quadKey);
    if (!q) {
      const span = TILE * 2 ** level;
      const rr0 = Math.max(ty * span, piece.r0), rr1 = Math.min((ty + 1) * span, piece.r1, p.rows);
      const c0 = tx * span, c1 = Math.min((tx + 1) * span, p.cols);
      if (rr1 <= rr0 || c1 <= c0) return true;
      const along0 = (rr0 - piece.r0) * p.rowScale, alongW = (rr1 - rr0) * p.rowScale;
      const across0 = c0 * p.colScale, acrossW = (c1 - c0) * p.colScale;
      const [x, y, w, h] = p.transpose ? [piece.x + along0, piece.y + across0, alongW, acrossW] : [piece.x + across0, piece.y + along0, acrossW, alongW];
      const material = new THREE.ShaderMaterial({
        vertexShader, fragmentShader, depthTest: false, depthWrite: false,
        uniforms: {
          tex: { value: tile.tex },
          uvRect: { value: new THREE.Vector4((c0 - tx * span) / span, (rr0 - ty * span) / span, (c1 - tx * span) / span, (rr1 - ty * span) / span) },
          transposed: { value: p.transpose ? 1 : 0 },
          ref: { value: this.tiles.rms.get(p.tensor) ?? 1 },
          level: { value: level },
        },
      });
      const mesh = new THREE.Mesh(this.geometry, material);
      mesh.position.set(x + w / 2, -(y + h / 2), 0);
      mesh.scale.set(w, h, 1);
      mesh.renderOrder = order;
      mesh.frustumCulled = false;
      this.scene.add(mesh);
      q = { mesh, material, frame: this.frame };
      this.quads.set(quadKey, q);
    }
    q.frame = this.frame;
    q.material.uniforms.tex.value = tile.tex;
    q.material.uniforms.ref.value = this.tiles.rms.get(p.tensor) ?? 1;
    return true;
  }

  /** Point the camera straight down at the view's centre, at the height that gives its zoom. */
  private place(view: View): void {
    const half = Math.tan((this.camera.fov * Math.PI) / 360);
    const dist = view.height / 2 / (view.s * half);
    this.camera.position.set(view.cx, -view.cy, dist);
    this.camera.near = dist * 0.1;
    this.camera.far = dist * 10;
    this.camera.lookAt(view.cx, -view.cy, 0);
    this.camera.updateProjectionMatrix();
  }
}
