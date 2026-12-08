// Loupe: a map of a language model's weights. In 2D, wheel or pinch zooms at the cursor and drag pans; in 3D,
// drag turns, right-drag pans and wheel zooms. Double-click flies into the module under the cursor, Escape flies
// out, 0 shows the whole model, 2 and 3 switch views, / searches. A click selects what is under the cursor for
// editing in the side panel.

import "./app.css";
import { onState, watchState } from "./api";
import { buildLayout } from "./layout";
import { Overlay, cellRect } from "./overlay";
import { NeuronView } from "./neurons";
import { Picker } from "./picker";
import { MapScene } from "./scene";
import { Side } from "./side";
import { Space } from "./space";
import { Targets } from "./targets";
import { Tiles } from "./tiles";
import type { Structure } from "./types";
import { Ui } from "./ui";

const $ = <T extends HTMLElement>(sel: string) => document.querySelector(sel) as T;

async function start(): Promise<void> {
  const structure: Structure = await (await fetch("/api/structure")).json();
  document.title = `${structure.model.ref.split("/").pop()} – Loupe`;
  const layout = buildLayout(structure);
  const gl = $<HTMLCanvasElement>("#gl"), ink = $<HTMLCanvasElement>("#ink"), search = $<HTMLInputElement>("#search");
  const tiles = new Tiles(), space = new Space(layout, gl), view = space.view;
  const scene = new MapScene(gl, layout, tiles), overlay = new Overlay(ink, layout, tiles);
  const ui = new Ui(structure, layout, tiles);
  const targets = new Targets(layout), side = new Side(), neurons = new NeuronView();
  new Picker();
  let dirty = true;
  let pointer: { x: number; y: number } | null = null;
  tiles.onLoad = () => { dirty = true; };
  // Every tool call returns the edits in force: redraw edited tensors and mark edited neurons, heads and layers.
  onState((s) => {
    tiles.setVersions(s.versions);
    overlay.marks = targets.marks(s.edits);
    dirty = true;
  });
  side.onEdited = () => { if (neurons.open) neurons.load(); };
  neurons.onPick = (layer, index) => {
    const t = targets.neuron(layer, index);
    if (!t) return;
    side.select([t]);
    side.inspect(layer, index);
    overlay.selected = t;
    dirty = true;
  };
  space.controls.addEventListener("change", () => { dirty = true; });
  ui.onFly((r, g, select) => {
    if (g < 0 && r === layout.bounds) space.home();
    else space.fly(r, g);
    overlay.selected = select ? { rect: r, g } : null;
    dirty = true;
  });

  const resize = () => {
    space.resize(innerWidth, innerHeight);
    scene.resize(innerWidth, innerHeight);
    overlay.resize(innerWidth, innerHeight);
    dirty = true;
  };
  resize();
  addEventListener("resize", resize);
  view.fit(layout.bounds, true, 0.04);
  view.minScale = view.s * 0.25;

  const modes = document.querySelectorAll<HTMLButtonElement>("#mode button");
  const setMode = (m: "2" | "3" | "n") => {
    neurons.show(m === "n");
    if (m === "3") space.to3D(); else if (m === "2") space.to2D();
    modes.forEach((b) => b.classList.toggle("on", b.dataset.mode === m));
    dirty = true;
  };
  modes.forEach((b) => b.addEventListener("click", () => setMode(b.dataset.mode as "2" | "3" | "n")));

  /* ---------- input in 2D (3D's is OrbitControls') ---------- */

  gl.addEventListener("wheel", (e) => {
    if (space.mode !== "2d") return;
    e.preventDefault();
    // Pinch arrives as a wheel event with ctrlKey and small deltas; mouse wheels may count lines.
    const rate = e.ctrlKey ? 0.012 : e.deltaMode === 1 ? 0.05 : 0.0022;
    view.zoomAt(e.clientX, e.clientY, Math.exp(-e.deltaY * rate));
    dirty = true;
  }, { passive: false });

  let drag: { x: number; y: number } | null = null;
  let moved = 0;
  gl.addEventListener("pointerdown", (e) => {
    moved = 0;
    if (space.mode !== "2d") return;
    drag = { x: e.clientX, y: e.clientY };
    gl.setPointerCapture(e.pointerId);
    gl.classList.add("dragging");
  });
  gl.addEventListener("pointermove", (e) => {
    if (pointer) moved += Math.abs(e.clientX - pointer.x) + Math.abs(e.clientY - pointer.y);
    pointer = { x: e.clientX, y: e.clientY };
    if (drag) {
      view.pan(e.clientX - drag.x, e.clientY - drag.y);
      drag = { x: e.clientX, y: e.clientY };
    }
    dirty = true;
  });
  gl.addEventListener("pointerup", (e) => {
    if (moved < 3) { // a click, not a drag: select what is under the cursor
      const hit = space.pick(e.clientX, e.clientY);
      const ts = hit ? targets.at(hit) : [];
      side.select(ts, ts[0]?.kind === "weight" ? tiles.value(ts[0].tensor, ts[0].row, ts[0].col) : undefined);
      overlay.selected = ts[0] ?? null;
    }
    drag = null;
    gl.classList.remove("dragging");
    dirty = true;
  });
  gl.addEventListener("pointercancel", () => { drag = null; gl.classList.remove("dragging"); });
  gl.addEventListener("pointerleave", () => { pointer = null; dirty = true; });

  // In: the outermost module under the cursor that framing would enlarge; inside a matrix, just closer.
  gl.addEventListener("dblclick", (e) => {
    const hit = space.pick(e.clientX, e.clientY);
    if (!hit) return;
    const [cx, cy, cw, ch] = cellRect(hit.placed, hit.piece, hit.row, hit.col);
    const at = ui.framesAt(cx + cw / 2, cy + ch / 2);
    const next = at.find((f) => space.closer(f) > 1.15);
    if (next) space.fly(next, next.group);
    else if (space.mode === "2d") view.zoomAt(e.clientX, e.clientY, 4);
    dirty = true;
  });

  addEventListener("keydown", (e) => {
    if (e.target === search) {
      if (e.key === "Enter") { ui.search(search.value); search.blur(); }
      if (e.key === "Escape") search.blur();
      return;
    }
    if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return;
    if (e.key === "/") { e.preventDefault(); search.focus(); search.select(); }
    else if (e.key === "0") space.home();
    else if (e.key === "2" || e.key === "3") setMode(e.key);
    else if (e.key === "Escape") {
      // Out: the innermost module around the centre that framing would shrink.
      const f = space.focus();
      const out = ui.framesAt(f.x, f.y).reverse().find((fr) => space.closer(fr) < 0.87);
      if (out) space.fly(out, out.group); else space.home();
    } else if (space.mode === "2d" && (e.key === "+" || e.key === "=")) view.zoomAt(view.width / 2, view.height / 2, 2);
    else if (space.mode === "2d" && e.key === "-") view.zoomAt(view.width / 2, view.height / 2, 0.5);
    else return;
    dirty = true;
  });

  /* ---------- frames ---------- */

  let last = performance.now();
  const loop = (now: number) => {
    const moving = space.update(Math.min(0.05, (now - last) / 1000));
    last = now;
    if (moving || dirty) {
      dirty = false;
      scene.draw(space);
      if (scene.fading) dirty = true;
      overlay.draw(space);
      ui.crumbs(space);
      ui.hover(space.width, space.height, pointer?.x ?? 0, pointer?.y ?? 0, pointer && !drag ? space.pick(pointer.x, pointer.y) : null);
    }
    requestAnimationFrame(loop);
  };
  requestAnimationFrame(loop);
  ui.progress();
  watchState();
}

start();
