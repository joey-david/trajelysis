// The 2D view: a centre and a zoom (screen pixels per weight). Wheel and drag ease towards a target; flights
// to a module follow van Wijk and Nuij's zoom-and-pan path, which pulls back before travelling far.
// y points down, as in the layout.

import { type ZoomInterpolator, interpolateZoom } from "d3-interpolate";

export interface Rect {
  x: number;
  y: number;
  w: number;
  h: number;
}

export class View {
  cx = 0;
  cy = 0;
  s = 1; // pixels per map unit
  private tx = 0;
  private ty = 0;
  private ts = 1;
  // While zooming at the cursor, the map point under it stays put for the whole animation.
  private anchor: { wx: number; wy: number; px: number; py: number } | null = null;
  private flight: { path: ZoomInterpolator; start: number; duration: number } | null = null;
  private soft = false; // easing slowly, while following a pass
  width = 1;
  height = 1;
  minScale = 1e-6;
  readonly maxScale = 120;

  get target() { return { cx: this.tx, cy: this.ty, s: this.ts }; }

  resize(width: number, height: number): void {
    this.width = width;
    this.height = height;
  }

  /** Frame a rectangle with a margin; `now` skips the animation. */
  fitScale(r: Rect, margin = 0.08): number {
    return Math.min(this.maxScale, (1 - 2 * margin) * Math.min(this.width / r.w, this.height / r.h));
  }

  /** `glide` drifts there softly, for following a stepped pass: each new target turns the drift without stopping it. */
  fit(r: Rect, now = false, margin = 0.08, glide = false): void {
    this.tx = r.x + r.w / 2;
    this.ty = r.y + r.h / 2;
    this.ts = this.fitScale(r, margin);
    this.anchor = null;
    this.flight = null;
    this.soft = glide && !now;
    if (now) { this.jump(); return; }
    if (glide) return;
    const path = interpolateZoom([this.cx, this.cy, this.width / this.s], [this.tx, this.ty, this.width / this.ts]);
    this.flight = { path, start: performance.now(), duration: Math.min(2200, Math.max(350, path.duration * 0.7)) };
  }

  /** Wheel or drag during a flight take over from where the flight is. */
  private land(): void {
    if (!this.flight) return;
    this.flight = null;
    this.tx = this.cx; this.ty = this.cy; this.ts = this.s;
  }

  /** Put the view somewhere at once, ending any motion. */
  set(cx: number, cy: number, s: number): void {
    this.anchor = null;
    this.flight = null;
    this.tx = cx; this.ty = cy; this.ts = Math.min(this.maxScale, Math.max(this.minScale, s));
    this.jump();
  }

  jump(): void {
    this.cx = this.tx; this.cy = this.ty; this.s = this.ts;
  }

  /** Zoom by `factor` keeping the map point under the screen point (px, py) still. */
  zoomAt(px: number, py: number, factor: number): void {
    this.land();
    this.soft = false;
    const [wx, wy] = this.anchor && this.anchor.px === px && this.anchor.py === py
      ? [this.anchor.wx, this.anchor.wy] : this.worldAt(px, py);
    this.anchor = { wx, wy, px, py };
    this.ts = Math.min(this.maxScale, Math.max(this.minScale, this.ts * factor));
    this.tx = wx - (px - this.width / 2) / this.ts;
    this.ty = wy - (py - this.height / 2) / this.ts;
  }

  pan(dx: number, dy: number): void {
    this.land();
    this.soft = false;
    this.anchor = null;
    this.tx -= dx / this.ts; this.ty -= dy / this.ts;
    this.cx -= dx / this.s; this.cy -= dy / this.s;
  }

  /** Ease towards the target; true while still moving. Zoom eases in log space so it feels even at every scale. */
  step(dt: number): boolean {
    if (this.flight) {
      const t = Math.min(1, (performance.now() - this.flight.start) / this.flight.duration);
      const e = t < 0.5 ? 4 * t ** 3 : 1 - (2 - 2 * t) ** 3 / 2; // ease in and out
      const [x, y, w] = this.flight.path(e);
      this.cx = x; this.cy = y; this.s = this.width / w;
      if (t < 1) return true;
      this.flight = null;
      this.jump();
      return false;
    }
    const a = 1 - Math.exp(-dt * (this.soft ? 3 : 14));
    const ls = Math.log(this.s), lt = Math.log(this.ts);
    this.s = Math.exp(ls + (lt - ls) * a);
    if (this.anchor) {
      const { wx, wy, px, py } = this.anchor;
      this.cx = wx - (px - this.width / 2) / this.s;
      this.cy = wy - (py - this.height / 2) / this.s;
    } else {
      this.cx += (this.tx - this.cx) * a;
      this.cy += (this.ty - this.cy) * a;
    }
    const moving = Math.abs(lt - Math.log(this.s)) > 1e-4 || Math.abs(this.tx - this.cx) * this.s > 0.05 || Math.abs(this.ty - this.cy) * this.s > 0.05;
    if (!moving) { this.jump(); this.anchor = null; this.soft = false; }
    return moving;
  }

  worldAt(px: number, py: number, target = false): [number, number] {
    const [cx, cy, s] = target ? [this.tx, this.ty, this.ts] : [this.cx, this.cy, this.s];
    return [cx + (px - this.width / 2) / s, cy + (py - this.height / 2) / s];
  }

  screenOf(x: number, y: number): [number, number] {
    return [(x - this.cx) * this.s + this.width / 2, (y - this.cy) * this.s + this.height / 2];
  }

  visible(margin = 0): Rect {
    const w = this.width / this.s, h = this.height / this.s;
    return { x: this.cx - w / 2 - margin * w, y: this.cy - h / 2 - margin * h, w: w * (1 + 2 * margin), h: h * (1 + 2 * margin) };
  }
}

export const overlaps = (a: Rect, b: Rect) => a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h;
