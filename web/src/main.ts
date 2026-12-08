// Loupe: a map of a language model's weights. In 2D, wheel or pinch zooms at the cursor and drag pans; in 3D,
// drag turns, right-drag pans and wheel zooms. Double-click flies into the module under the cursor, Escape flies
// out, 0 shows the whole model, 2 and 3 switch views, / searches. Agents edit the model through the API; their
// edits show here as they make them.

import "./app.css";
import { Activity } from "./activity";
import { onState, watchState } from "./api";
import { Chat } from "./chat";
import { buildLayout } from "./layout";
import { Overlay, cellRect } from "./overlay";
import { NeuronView } from "./neurons";
import { Picker } from "./picker";
import { MapScene } from "./scene";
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
  const targets = new Targets(layout), neurons = new NeuronView();
  new Picker();
  // A stepped answer lights its pass: what has run, the part running now, and a veil over the rest.
  const chat = new Chat(), stepped = new Activity();
  chat.onStep = (pass, step, follow) => {
    if (pass && step) {
      stepped.setPass(pass, step);
      overlay.activity = stepped;
      const where = targets.pass(pass.order, step);
      overlay.veil = where.veil;
      overlay.current = where.current;
      if (follow && where.current) {
        // Frame the part in the map left of the panel, not under it.
        const r = where.current.rect, panel = 420 / innerWidth;
        space.fly({ ...r, w: r.w / (1 - panel) }, where.current.g);
      }
    } else {
      overlay.activity = lit.classList.contains("on") ? activity : null;
      overlay.veil = [];
      overlay.current = null;
    }
    dirty = true;
  };
  ui.operate();
  let dirty = true;
  let arrived = false; // tiles came in: redrawn a few times a second, so loading leaves time to fetch
  let pointer: { x: number; y: number } | null = null;
  tiles.onLoad = () => { arrived = true; };
  // Every tool call returns the edits in force: redraw edited tensors and mark edited neurons, heads and layers.
  // A new run lights the neurons and heads that fired; the button in the legend turns that off and on.
  const activity = new Activity(), lit = $<HTMLButtonElement>("#lit");
  let run = 0, edits = "";
  lit.addEventListener("click", () => {
    overlay.activity = overlay.activity ? null : activity;
    lit.classList.toggle("on", overlay.activity !== null);
    dirty = true;
  });
  onState(async (s) => {
    tiles.setVersions(s.versions);
    overlay.marks = targets.marks(s.edits);
    dirty = true;
    if (JSON.stringify(s.edits) !== edits) { edits = JSON.stringify(s.edits); chat.refresh(); }
    if (s.run && s.run.n !== run) {
      run = s.run.n;
      await activity.load();
      overlay.activity = activity;
      lit.hidden = false;
      lit.classList.add("on");
      lit.querySelector("span")!.textContent = `Lit by “${s.run.prompt.length > 40 ? `${s.run.prompt.slice(0, 39)}…` : s.run.prompt}”`;
      if (neurons.open) neurons.load();
      dirty = true;
    }
  });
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
  gl.addEventListener("pointerup", () => {
    if (moved < 3) overlay.selected = null; // a click, not a drag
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

  let last = performance.now(), drawn = 0;
  const loop = (now: number) => {
    const moving = space.update(Math.min(0.05, (now - last) / 1000));
    last = now;
    if (moving || dirty || ((arrived || scene.fading) && now - drawn > 80)) {
      dirty = arrived = false;
      drawn = now;
      scene.draw(space);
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
