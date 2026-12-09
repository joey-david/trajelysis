// Loupe: a map of a language model's weights. In 2D, wheel or pinch zooms at the cursor and drag pans; in 3D,
// drag turns, right-drag pans and wheel zooms. Double-click flies into the module under the cursor, Escape flies
// out, 0 shows the whole model, 2 and 3 switch views, / searches. Agents edit the model through the API; their
// edits show here as they make them.

import "./app.css";
import { Activity, type Flow, type Packed, unpack } from "./activity";
import { onState, watchState } from "./api";
import { type Answer, Chat } from "./chat";
import { Concept } from "./concept";
import { buildLayout } from "./layout";
import { Overlay, cellRect } from "./overlay";
import { NeuronView } from "./neurons";
import { Picker } from "./picker";
import { MapScene } from "./scene";
import { Space } from "./space";
import { Targets, groupRect, layerOf } from "./targets";
import { Tiles } from "./tiles";
import type { Structure } from "./types";
import type { Rect } from "./view";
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
  // What lights the map: a stepped answer's pass while the conversation is open, else the latest agent run if
  // its switch is on. Both colour the weights by the heat ramp; a pass also veils what has not run yet, outlines
  // the part running now, draws its route through the layers and marks the token rows read and in the running.
  const config = structure.model.config;
  const chat = new Chat(structure.model.ref, Number(config.num_hidden_layers ?? config.n_layer ?? 0), Number(config.num_attention_heads ?? config.n_head ?? 1));
  const stepped = new Activity(), activity = new Activity(), changed = new Activity(), lit = $<HTMLButtonElement>("#lit");
  let diffShown = false;
  let passShown = false;
  const concept = new Concept();
  const light = () => {
    // A word looked up, then what the edits changed, take over the map; the pass's marks step aside meanwhile.
    const over = concept.lit ? { a: concept.lit, label: `tied to “${concept.text}”` } : diffShown ? { a: changed, label: "changed by the edits" } : null;
    const a = over?.a ?? (passShown ? stepped : lit.classList.contains("on") ? activity : null);
    overlay.quiet = over !== null;
    // The legend's activity key says what lights the map; only an agent's run can be switched off there.
    const fixed = over !== null || passShown;
    lit.hidden = !fixed && run === 0;
    lit.classList.toggle("pass", fixed);
    lit.querySelector("span")!.textContent = over ? over.label : passShown ? "activity" : litLabel;
    scene.activity = a;
    ui.activity = a;
    if (neurons.open) refreshNeurons();
    dirty = true;
  };
  concept.onChange = () => { if (concept.text) chat.suggestWord(concept.text); light(); };
  chat.onDiff = (d) => {
    diffShown = d !== null;
    if (d) {
      const byLayer = (rec: Record<string, Packed>) => new Map(Object.entries(rec).map(([l, p]) => [Number(l), unpack(p)]));
      changed.setUnits(byLayer(d.map.neurons), byLayer(d.map.heads), [0.9, 0.5]);
    }
    light();
  };
  // A unit picked in the lookup: frame it with some of its neighbours, and outline it.
  concept.onPick = (layer, role, index) => {
    const p = layout.placed.find((q) => q.node.role === role && q.groups && layerOf(q.node.path) === layer);
    if (!p) return;
    const r = groupRect(p, index), wide = r.w < r.h, pad = (wide ? r.w : r.h) * (role === "down" ? 40 : 2);
    space.fly(wide ? { x: r.x - pad, y: r.y, w: r.w + 2 * pad, h: r.h } : { x: r.x, y: r.y - pad, w: r.w, h: r.h + 2 * pad }, p.group);
    overlay.selected = { rect: r, g: p.group };
    dirty = true;
  };
  const refreshNeurons = () => {
    const shown = concept.lit ?? (diffShown ? changed : passShown ? stepped : null);
    if (shown) { const n = shown.neuronRows(); neurons.set(n.names, n.rows); } else neurons.load();
  };
  const embedding = layout.placed.find((p) => p.node.kind === "embedding"), unembedding = layout.placed.find((p) => p.node.kind === "lm_head") ?? embedding;
  const shown = (t: string) => JSON.stringify(t).slice(1, -1);
  let flowAt = "";
  let stood: { pass: number; step: { index: number; sub: number } } | null = null; // where the pass was at the last step
  // Follow: keep the running part in the free space (below the top bar, above the stepping bar, left of the
  // conversation). While it is there and not tiny, the camera stays put; else it glides to frame the whole layer,
  // so stepping through a layer's parts moves the view once per layer, not once per part.
  const follow_ = (part: { rect: Rect; g: number }, layer: number | undefined) => {
    const free = { x0: 0, y0: 64, x1: innerWidth - (document.body.classList.contains("talking") ? 364 : 0), y1: innerHeight - 150 };
    const q = [[0, 0], [1, 0], [1, 1], [0, 1]].map(([u, v]) => space.project(part.rect.x + u * part.rect.w, part.rect.y + v * part.rect.h, part.g));
    if (q.every((p) => p)) {
      const xs = q.map((p) => p![0]), ys = q.map((p) => p![1]);
      const inside = Math.min(...xs) >= free.x0 && Math.max(...xs) <= free.x1 && Math.min(...ys) >= free.y0 && Math.max(...ys) <= free.y1;
      const big = Math.max(...xs) - Math.min(...xs) > 0.15 * (free.x1 - free.x0) || Math.max(...ys) - Math.min(...ys) > 0.15 * (free.y1 - free.y0);
      if (inside && big) return;
    }
    const block = layer === undefined ? undefined : layout.frames.find((f) => f.kind === "block" && /\.\d+$/.test(f.node.path) && layerOf(f.node.path) === layer);
    const r: Rect = block ?? part.rect, g = block ? block.group : part.g;
    const fx = (free.x1 - free.x0) / innerWidth, top = free.y0 / innerHeight, fy = (free.y1 - free.y0) / innerHeight, h = r.h / fy;
    space.fly({ x: r.x, y: r.y - top * h, w: r.w / fx, h }, g, true);
  };
  chat.onStep = (answer: Answer | null, pass, step, follow) => {
    passShown = !!(answer && pass && step);
    if (answer && pass && step) {
      stepped.setPass(pass, step);
      const where = targets.pass(pass.order, step);
      overlay.veil = where.veil;
      overlay.current = where.current;
      overlay.route = { order: pass.order, step, activity: stepped };
      // The token being read, in the embedding; the likeliest next tokens, in the unembedding.
      const ended = step.index >= pass.order.length, reading = answer.tokens[answer.tokens.length - 1 - (ended ? 1 : 0)];
      const lens = [...answer.record!.lens].reverse().find((l) => l.top.length);
      overlay.rows = [
        ...(embedding && reading ? [{ tensor: embedding.tensor, row: reading[2], text: `reads “${shown(reading[0])}”`, t: 0.6 }] : []),
        ...(unembedding && lens && step.index >= 0 ? lens.top.filter(([, p], k) => k === 0 || p >= 0.02).slice(0, 3).map(([w, p, id]) => ({ tensor: unembedding.tensor, row: id, text: `“${shown(w)}” ${Math.round(p * 100)}%`, t: 0.3 + 0.7 * p })) : []),
      ];
      // How much each part of the current layer's matrices carried: asked for once per stop.
      const key = `${answer.pass}:${step.index}:${step.sub}:${answer.tokens.length}`;
      if (step.index >= 0 && step.index < pass.order.length && key !== flowAt) {
        flowAt = key;
        fetch(`/api/flow?index=${step.index}`).then((r) => r.json()).then((maps: Flow) => { stepped.setFlow(pass.order[step.index], maps); dirty = true; });
      }
      // The pass travels from where it last stood to here: a pulse runs along the way (not when looking back).
      const from = stood && stood.pass === answer.pass ? stood.step : { index: -1, sub: 3 };
      if (!stood || stood.pass !== answer.pass || from.index < step.index || (from.index === step.index && from.sub < step.sub)) {
        overlay.pulse = { path: targets.route(pass.order, from, step), start: performance.now() };
      }
      stood = { pass: answer.pass, step };
      if (follow && where.current) follow_(where.current, pass.order[step.index]);
    } else {
      overlay.veil = [];
      overlay.current = null;
      overlay.route = null;
      overlay.rows = [];
      overlay.pulse = null;
      stood = null;
    }
    light();
  };
  ui.operate();
  let dirty = true;
  let arrived = false; // tiles came in: redrawn a few times a second, so loading leaves time to fetch
  let pointer: { x: number; y: number } | null = null;
  tiles.onLoad = () => { arrived = true; };
  // Every tool call returns the edits in force: redraw edited tensors and mark edited neurons, heads and layers.
  // A new run lights the neurons and heads that fired; the key in the legend turns that off and on.
  let run = 0, edits = "", litLabel = "";
  lit.addEventListener("click", () => {
    if (lit.classList.contains("pass")) return; // a pass or a looked-up word is always shown lit
    lit.classList.toggle("on");
    light();
  });
  onState(async (s) => {
    tiles.setVersions(s.versions);
    overlay.marks = targets.marks(s.edits);
    dirty = true;
    if (JSON.stringify(s.edits) !== edits) { edits = JSON.stringify(s.edits); chat.refresh(); }
    if (s.run && s.run.n !== run) {
      run = s.run.n;
      await activity.load();
      litLabel = `lit by “${s.run.prompt.length > 40 ? `${s.run.prompt.slice(0, 39)}…` : s.run.prompt}”`;
      lit.classList.add("on");
      light();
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
    if (m === "n") refreshNeurons();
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
    if (moving || dirty || overlay.animating || scene.animating || ((arrived || scene.fading) && now - drawn > 80)) {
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
