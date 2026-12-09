// The camera, in two modes. On the flat map (t = 0) it looks straight at the map and the 2D View drives it. In
// 3D (t = 1) every layer is a card stacked along z and OrbitControls drives it. Switching animates t, which
// slides each card from its map place to its stack place, while the camera turns about the point it looks at.

import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { type Layout, type Piece, type Placed, cellAt } from "./layout";
import { type Rect, View } from "./view";

const FOV = 30;
const MORPH = 1300; // ms to lay the tower flat or stand it up

export type Viewpoint = { mode: "2d"; cx: number; cy: number; s: number } | { mode: "3d"; target: THREE.Vector3; position: THREE.Vector3 };
const AZ = (-50 * Math.PI) / 180; // the stack is seen from the front-left...
const EL = (20 * Math.PI) / 180; // ...and a little above

// What the camera looks at (a map point of a group), and from where: turned `az` about the vertical axis from
// straight on, and raised `el` above the horizontal.
interface Pose {
  x: number;
  y: number;
  g: number;
  dist: number;
  az: number;
  el: number;
}

export interface Pick {
  placed: Placed;
  piece: Piece;
  row: number;
  col: number;
  scale: number; // screen pixels per map unit there
}

const ease = (k: number) => (k < 0.5 ? 4 * k ** 3 : 1 - (2 - 2 * k) ** 3 / 2);

export class Space {
  readonly camera = new THREE.PerspectiveCamera(FOV, 1, 1, 10);
  readonly view = new View();
  readonly controls: OrbitControls;
  t = 0;
  width = 1;
  height = 1;
  private morph: { from: Pose; to: Pose; up: boolean; start: number } | null = null;
  private tween: { from: THREE.Vector3; to: THREE.Vector3; d0: number; d1: number; start: number; dirs?: [THREE.Vector3, THREE.Vector3] } | null = null;
  private chase: { to: THREE.Vector3; d: number } | null = null; // drifting after a stepped pass
  private ray = new THREE.Raycaster();
  private v = new THREE.Vector3();

  constructor(private layout: Layout, dom: HTMLElement) {
    this.controls = new OrbitControls(this.camera, dom);
    Object.assign(this.controls, { enabled: false, enableDamping: true, dampingFactor: 0.12, zoomToCursor: true, screenSpacePanning: true });
  }

  get mode(): "2d" | "3d" | "moving" { return this.morph ? "moving" : this.t === 0 ? "2d" : "3d"; }

  resize(w: number, h: number): void {
    this.width = w; this.height = h;
    this.view.resize(w, h);
    this.camera.aspect = w / h;
  }

  private get focal(): number { return this.height / 2 / Math.tan((FOV * Math.PI) / 360); }

  /** A group's displacement at the current t. */
  offset(g: number, t = this.t): [number, number, number] {
    const o = this.layout.groups[g]?.offset;
    return o ? [o[0] * t, o[1] * t, o[2] * t] : [0, 0, 0];
  }

  world(x: number, y: number, g: number, t = this.t, out = new THREE.Vector3()): THREE.Vector3 {
    const o = this.offset(g, t);
    return out.set(x + o[0], -(y + o[1]), o[2]);
  }

  /** Screen position of a map point, or null behind the camera. */
  project(x: number, y: number, g: number): [number, number] | null {
    const v = this.world(x, y, g, this.t, this.v).project(this.camera);
    if (v.z > 1 || v.z < -1) return null;
    return [((v.x + 1) / 2) * this.width, ((1 - v.y) / 2) * this.height];
  }

  /** Advance animations and place the camera; true while anything moves. */
  update(dt: number): boolean {
    if (this.morph) return this.stepMorph();
    if (this.t === 0) {
      const moving = this.view.step(dt);
      this.lookDown();
      return moving;
    }
    if (this.chase) { // ease towards it at a steady rate, so a newer target bends the drift instead of restarting it
      const a = 1 - Math.exp(-dt * 3), dir = this.camera.position.clone().sub(this.controls.target).normalize();
      const d = this.camera.position.distanceTo(this.controls.target), d1 = Math.exp(Math.log(d) + (Math.log(this.chase.d) - Math.log(d)) * a);
      this.controls.target.lerp(this.chase.to, a);
      this.camera.position.copy(this.controls.target).addScaledVector(dir, d1);
      if (this.controls.target.distanceTo(this.chase.to) < 1e-3 * d && Math.abs(d1 - this.chase.d) < 1e-3 * d) this.chase = null;
    }
    if (this.tween) {
      const k = Math.min(1, (performance.now() - this.tween.start) / 900), e = ease(k);
      const dir = this.tween.dirs ? this.tween.dirs[0].clone().lerp(this.tween.dirs[1], e).normalize() : this.camera.position.clone().sub(this.controls.target).normalize();
      this.controls.target.lerpVectors(this.tween.from, this.tween.to, e);
      this.camera.position.copy(this.controls.target).addScaledVector(dir, Math.exp(Math.log(this.tween.d0) * (1 - e) + Math.log(this.tween.d1) * e));
      if (k >= 1) this.tween = null;
    }
    const moved = this.controls.update();
    this.clip(this.camera.position.distanceTo(this.controls.target));
    return moved || this.tween !== null || this.chase !== null;
  }

  private lookDown(): void {
    const v = this.view, dist = this.focal / v.s;
    this.camera.position.set(v.cx, -v.cy, dist);
    this.camera.lookAt(v.cx, -v.cy, 0);
    this.clip(dist);
  }

  private clip(dist: number): void {
    this.camera.near = dist * 0.02;
    this.camera.far = dist * 60 + this.extent() * 4;
    this.camera.updateProjectionMatrix();
  }

  private extent(): number {
    const zs = this.layout.groups.map((g) => g.offset[2]);
    return zs.length ? Math.max(...zs) - Math.min(...zs) : 1;
  }

  private groupAt(x: number, y: number): number {
    return this.layout.groups.findIndex((g) => x >= g.x && x < g.x + g.w && y >= g.y && y < g.y + g.h);
  }

  /** The map point the camera centres on, its group, and the scale there. */
  focus(): { x: number; y: number; g: number; scale: number } {
    if (this.t === 0) return { x: this.view.cx, y: this.view.cy, g: this.groupAt(this.view.cx, this.view.cy), scale: this.view.s };
    const p = this.mapPoint(this.controls.target);
    return { ...p, scale: this.focal / this.camera.position.distanceTo(this.controls.target) };
  }

  /** A tower point as a map point on the nearest plate. */
  private mapPoint(w: THREE.Vector3): { x: number; y: number; g: number } {
    let g = -1, best = Infinity;
    this.layout.groups.forEach((gr, i) => {
      const d = Math.abs(gr.offset[2] - w.z);
      if (d < best) { best = d; g = i; }
    });
    const o = this.offset(g, 1);
    return { x: w.x - o[0], y: -w.y - o[1], g };
  }

  /* ---------- switching ---------- */

  /** Distance at which the whole stack fits the screen. */
  private towerDist(): number {
    const blocks = this.layout.groups.filter((g) => g.offset[2] >= 0);
    const w = this.extent() * Math.abs(Math.sin(AZ)) + Math.max(...blocks.map((g) => g.w)) * Math.cos(AZ);
    const h = Math.max(...blocks.map((g) => g.h));
    // Near cards look larger than this flat estimate allows, hence the wide margin.
    return (1.45 * Math.max(w / this.camera.aspect, h)) / (2 * Math.tan((FOV * Math.PI) / 360));
  }

  private towerCentre(): THREE.Vector3 {
    const zs = this.layout.groups.map((g) => g.offset[2]);
    return new THREE.Vector3(0, 0, (Math.max(...zs) + Math.min(...zs)) / 2);
  }

  toggle(): void {
    if (this.mode === "2d") this.to3D();
    else if (this.mode === "3d") this.to2D();
  }

  /** Turn a switch still under way back the way it came, from where it has got to (the easing is symmetric, so
   *  running it backwards from the mirrored time keeps every pose continuous). True if there was one to turn. */
  private reverse(up: boolean): boolean {
    const m = this.morph;
    if (!m || m.up === up) return !!m;
    const k = Math.min(1, (performance.now() - m.start) / MORPH);
    this.morph = { from: m.to, to: m.from, up, start: performance.now() - (1 - k) * MORPH };
    return true;
  }

  to3D(): void {
    if (this.reverse(true) || this.mode !== "2d") return;
    const v = this.view, dist = this.focal / v.s;
    const from: Pose = { x: v.cx, y: v.cy, g: this.groupAt(v.cx, v.cy), dist, az: 0, el: 0 };
    let to: Pose = { ...from, az: AZ, el: EL };
    // From the whole map, to the whole stack.
    if (v.s < 1.5 * v.fitScale(this.layout.bounds, 0.04) || from.g < 0) {
      const c = this.mapPoint(this.towerCentre());
      to = { ...c, dist: this.towerDist(), az: AZ, el: EL };
    }
    this.morph = { from, to, up: true, start: performance.now() };
  }

  /** Lay the tower flat; `onto` is a map rectangle to land framing (else where the camera looks, or the whole map). */
  to2D(onto?: Rect): void {
    if (this.reverse(false) || this.mode !== "3d") return;
    this.tween = null;
    this.controls.enabled = false;
    const c = this.camera.position.clone().sub(this.controls.target), dist = c.length();
    const from: Pose = { ...this.mapPoint(this.controls.target), dist, az: Math.atan2(c.x, c.z), el: Math.asin(c.y / dist) };
    let to: Pose = { ...from, az: 0, el: 0 };
    if (onto || dist > 0.7 * this.towerDist()) {
      const b = onto ?? this.layout.bounds;
      to = { x: b.x + b.w / 2, y: b.y + b.h / 2, g: -1, dist: this.focal / this.view.fitScale(b, onto ? 0.08 : 0.04), az: 0, el: 0 };
    }
    this.morph = { from, to, up: false, start: performance.now() };
  }

  private stepMorph(): boolean {
    const m = this.morph!;
    const k = Math.min(1, (performance.now() - m.start) / MORPH), e = ease(k);
    this.t = m.up ? e : 1 - e;
    const target = this.world(m.from.x, m.from.y, m.from.g).lerp(this.world(m.to.x, m.to.y, m.to.g), e);
    const dist = Math.exp(Math.log(m.from.dist) * (1 - e) + Math.log(m.to.dist) * e);
    const az = m.from.az + (m.to.az - m.from.az) * e, el = m.from.el + (m.to.el - m.from.el) * e;
    this.camera.position.set(Math.cos(el) * Math.sin(az), Math.sin(el), Math.cos(el) * Math.cos(az)).multiplyScalar(dist).add(target);
    this.camera.lookAt(target);
    this.clip(dist);
    if (k < 1) return true;
    this.morph = null;
    if (m.up) {
      this.controls.target.copy(target);
      this.controls.enabled = true;
      this.controls.update();
    } else {
      this.view.set(m.to.x, m.to.y, this.focal / m.to.dist);
      this.lookDown();
    }
    return true;
  }

  /* ---------- moving about ---------- */

  /** Frame a map rectangle of a group. */
  fly(r: Rect, g: number, glide = false): void {
    if (this.mode === "2d") { this.view.fit(r, false, 0.08, glide); return; }
    if (this.mode !== "3d") return;
    // A module spread over several cards: aim at the middle of them.
    const cards = this.layout.groups.map((gr, i) => ({ gr, i }))
      .filter(({ gr }) => gr.x >= r.x - 1 && gr.y >= r.y - 1 && gr.x + gr.w <= r.x + r.w + 1 && gr.y + gr.h <= r.y + r.h + 1);
    const to = cards.length > 1
      ? cards.reduce((v, { gr, i }) => v.add(this.world(gr.x + gr.w / 2, gr.y + gr.h / 2, i, 1)), new THREE.Vector3()).divideScalar(cards.length)
      : this.world(r.x + r.w / 2, r.y + r.h / 2, g, 1);
    const d1 = Math.max(r.w / this.camera.aspect, r.h) / 0.84 / (2 * Math.tan((FOV * Math.PI) / 360));
    if (glide) { this.tween = null; this.chase = { to, d: d1 }; return; }
    this.chase = null;
    this.tween = { from: this.controls.target.clone(), to, d0: this.camera.position.distanceTo(this.controls.target), d1, start: performance.now() };
  }

  /** Where the camera is, to come back to: the flat map's centre and scale, or the tower camera's aim and place. */
  viewpoint(): Viewpoint {
    const v = this.view.target;
    return this.mode === "3d" ? { mode: "3d", target: this.controls.target.clone(), position: this.camera.position.clone() } : { mode: "2d", ...v };
  }

  /** Fly back to a viewpoint taken in the same mode. */
  restore(p: Viewpoint): void {
    if (p.mode !== this.mode) return;
    if (p.mode === "2d") { const w = this.view.width / p.s, h = this.view.height / p.s; this.view.fit({ x: p.cx - w / 2, y: p.cy - h / 2, w, h }, false, 0); return; }
    const dir0 = this.camera.position.clone().sub(this.controls.target).normalize(), dir1 = p.position.clone().sub(p.target).normalize();
    this.chase = null;
    this.tween = { from: this.controls.target.clone(), to: p.target.clone(), d0: this.camera.position.distanceTo(this.controls.target), d1: p.position.distanceTo(p.target), start: performance.now(), dirs: [dir0, dir1] };
  }

  /** The user took the camera: stop any drift or flight towards a part. */
  hold(): void { this.chase = null; this.tween = null; }

  /** The whole model: the map, or the tower. */
  home(): void {
    if (this.mode === "2d") { this.view.fit(this.layout.bounds, false, 0.04); return; }
    if (this.mode !== "3d") return;
    const to = this.towerCentre();
    this.chase = null;
    this.tween = { from: this.controls.target.clone(), to, d0: this.camera.position.distanceTo(this.controls.target), d1: this.towerDist(), start: performance.now() };
  }

  /** Scale that framing a rectangle would give, against the current one (above 1 means closer). */
  closer(r: Rect): number {
    return this.view.fitScale(r) / this.focus().scale;
  }

  /** The weight under a screen point: the nearest plate the cursor's ray meets. */
  pick(px: number, py: number): Pick | null {
    this.ray.setFromCamera(new THREE.Vector2((px / this.width) * 2 - 1, 1 - (py / this.height) * 2), this.camera);
    const { origin: o, direction: d } = this.ray.ray;
    let best: Pick | null = null, bestS = Infinity;
    for (const p of this.layout.placed) {
      const off = this.offset(p.group);
      if (Math.abs(d.z) < 1e-12) continue;
      const s = (off[2] - o.z) / d.z;
      if (s <= 0 || s >= bestS) continue;
      const x = o.x + s * d.x - off[0], y = -(o.y + s * d.y) - off[1];
      for (const piece of p.pieces) {
        const cell = cellAt(p, piece, x, y);
        if (!cell) continue;
        bestS = s;
        best = { placed: p, piece, row: cell[0], col: cell[1], scale: this.focal / (s * d.length()) };
      }
    }
    return best;
  }
}
