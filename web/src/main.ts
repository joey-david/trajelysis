// Loupe: a map of a language model's weights. Wheel or pinch zooms at the cursor, drag pans, double-click
// flies into the module under the cursor, Escape flies out, 0 shows the whole model, / searches.

import "./app.css";
import { buildLayout } from "./layout";
import { Overlay } from "./overlay";
import { MapScene } from "./scene";
import { Tiles } from "./tiles";
import type { Structure } from "./types";
import { Ui } from "./ui";
import { View } from "./view";

const $ = <T extends HTMLElement>(sel: string) => document.querySelector(sel) as T;

async function start(): Promise<void> {
  const structure: Structure = await (await fetch("/api/structure")).json();
  document.title = `${structure.model.ref.split("/").pop()} – Loupe`;
  const layout = buildLayout(structure);
  const gl = $<HTMLCanvasElement>("#gl"), ink = $<HTMLCanvasElement>("#ink"), search = $<HTMLInputElement>("#search");
  const view = new View(), tiles = new Tiles();
  const scene = new MapScene(gl, layout, tiles), overlay = new Overlay(ink, layout, tiles);
  const ui = new Ui(structure, layout, tiles);
  let dirty = true;
  let pointer: { x: number; y: number } | null = null;
  tiles.onLoad = () => { dirty = true; };
  ui.onFly((r, select) => {
    view.fit(r);
    overlay.selected = select ? r : null;
    dirty = true;
  });

  const resize = () => {
    view.resize(innerWidth, innerHeight);
    scene.resize(innerWidth, innerHeight);
    overlay.resize(innerWidth, innerHeight);
    dirty = true;
  };
  resize();
  addEventListener("resize", resize);
  view.fit(layout.bounds, true, 0.04);
  view.minScale = view.s * 0.25;

  /* ---------- input ---------- */

  gl.addEventListener("wheel", (e) => {
    e.preventDefault();
    // Pinch arrives as a wheel event with ctrlKey and small deltas; mouse wheels may count lines.
    const rate = e.ctrlKey ? 0.012 : e.deltaMode === 1 ? 0.05 : 0.0022;
    view.zoomAt(e.clientX, e.clientY, Math.exp(-e.deltaY * rate));
    dirty = true;
  }, { passive: false });

  let drag: { x: number; y: number } | null = null;
  let moved = 0;
  gl.addEventListener("pointerdown", (e) => {
    drag = { x: e.clientX, y: e.clientY };
    moved = 0;
    gl.setPointerCapture(e.pointerId);
    gl.classList.add("dragging");
  });
  gl.addEventListener("pointermove", (e) => {
    pointer = { x: e.clientX, y: e.clientY };
    if (drag) {
      view.pan(e.clientX - drag.x, e.clientY - drag.y);
      moved += Math.abs(e.clientX - drag.x) + Math.abs(e.clientY - drag.y);
      drag = { x: e.clientX, y: e.clientY };
    }
    dirty = true;
  });
  const release = () => {
    if (drag && moved < 3) overlay.selected = null; // a click, not a drag
    drag = null;
    gl.classList.remove("dragging");
  };
  gl.addEventListener("pointerup", release);
  gl.addEventListener("pointercancel", release);
  gl.addEventListener("pointerleave", () => { pointer = null; dirty = true; });

  // In: the outermost module under the cursor that framing would enlarge; inside a matrix, just closer.
  gl.addEventListener("dblclick", (e) => {
    const [x, y] = view.worldAt(e.clientX, e.clientY);
    const next = ui.framesAt(x, y).find((f) => view.fitScale(f) > 1.15 * view.s);
    if (next) view.fit(next);
    else view.zoomAt(e.clientX, e.clientY, 4);
    dirty = true;
  });

  addEventListener("keydown", (e) => {
    if (e.target === search) {
      if (e.key === "Enter") { ui.search(search.value); search.blur(); }
      if (e.key === "Escape") search.blur();
      return;
    }
    if (e.key === "/") { e.preventDefault(); search.focus(); search.select(); }
    else if (e.key === "0") view.fit(layout.bounds, false, 0.04);
    else if (e.key === "Escape") {
      // Out: the innermost module around the centre that framing would shrink.
      const out = ui.framesAt(view.cx, view.cy).reverse().find((f) => view.fitScale(f) < 0.87 * view.s);
      view.fit(out ?? layout.bounds, false, out ? 0.08 : 0.04);
    } else if (e.key === "+" || e.key === "=") view.zoomAt(view.width / 2, view.height / 2, 2);
    else if (e.key === "-") view.zoomAt(view.width / 2, view.height / 2, 0.5);
    else return;
    dirty = true;
  });

  /* ---------- frames ---------- */

  let last = performance.now();
  const loop = (now: number) => {
    const moving = view.step(Math.min(0.05, (now - last) / 1000));
    last = now;
    if (moving || dirty) {
      dirty = false;
      scene.draw(view);
      overlay.draw(view);
      ui.crumbs(view);
      ui.hover(view, pointer?.x ?? 0, pointer?.y ?? 0, pointer && !drag ? ui.hit(...view.worldAt(pointer.x, pointer.y)) : null);
    }
    requestAnimationFrame(loop);
  };
  requestAnimationFrame(loop);
  ui.progress();
}

start();
