// Loupe: a map of a language model's weights. In 2D, wheel or pinch zooms at the cursor and drag pans; in 3D,
// drag turns, right-drag pans and wheel zooms. Double-click flies into the module under the cursor, Escape flies
// out, 0 shows the whole model, 2 and 3 switch views. Agents edit the model through the API; their
// edits show here as they make them.

import "./app.css";
import { Activity, type Flow, type Packed, type Step, unpack } from "./activity";
import { type Aim, aimAt, aimRect, framesAt } from "./aim";
import { onState, watchState } from "./api";
import { type Answer, Chat } from "./chat";
import { Concept } from "./concept";
import { Editor } from "./editor";
import { Glass } from "./glass";
import { type Frame, buildLayout, regionRect } from "./layout";
import { Overlay } from "./overlay";
import { NeuronView } from "./neurons";
import { Picker } from "./picker";
import { MapScene } from "./scene";
import { Space } from "./space";
import { type At, Targets, groupRect, layerOf } from "./targets";
import { Tiles } from "./tiles";
import type { Structure } from "./types";
import type { Rect } from "./view";
import { Ui } from "./ui";

const $ = <T extends HTMLElement>(sel: string) => document.querySelector(sel) as T;

async function start(): Promise<void> {
  const structure: Structure = await (await fetch("/api/structure")).json();
  document.title = `${structure.model.ref.split("/").pop()} – Loupe`;
  const layout = buildLayout(structure);
  const gl = $<HTMLCanvasElement>("#gl"), ink = $<HTMLCanvasElement>("#ink");
  const tiles = new Tiles(), space = new Space(layout, gl), view = space.view;
  const scene = new MapScene(gl, layout, tiles), overlay = new Overlay(ink, layout, tiles);
  const ui = new Ui(structure, layout, tiles);
  const targets = new Targets(layout), neurons = new NeuronView();
  new Picker();
  const editor = new Editor(tiles);
  // What lights the map: a stepped answer's pass while the conversation is open, else the latest agent run if
  // its switch is on. Both colour the weights by the heat ramp; a pass also veils what has not run yet, outlines
  // the part running now, draws its route through the layers and marks the token rows read and in the running.
  const config = structure.model.config;
  const chat = new Chat(structure.model.ref, Number(config.num_hidden_layers ?? config.n_layer ?? 0), Number(config.num_attention_heads ?? config.n_head ?? 1));
  const stepped = new Activity(), activity = new Activity(), changed = new Activity(), lit = $<HTMLInputElement>("#lit");
  let diffShown = false;
  let passShown = false;
  const concept = new Concept();
  const light = () => {
    // A word looked up, then what the edits changed, take over the map; the pass's marks step aside meanwhile.
    const over = concept.lit ? { a: concept.lit, label: `tied to “${concept.text}”` } : diffShown ? { a: changed, label: "changed by the edits" } : null;
    const a = over?.a ?? (passShown ? stepped : lit.checked ? activity : null);
    overlay.quiet = over !== null;
    // The key says what lights the map; only an agent's run can be switched off there.
    const fixed = over !== null || passShown;
    $("#lit-row").hidden = !fixed && run === 0;
    lit.hidden = fixed;
    $("#lit-label").textContent = over ? `Activity ${over.label}` : passShown ? "Activity in this pass" : `Activity ${litLabel}`;
    $("#key-open").classList.toggle("dim", !a);
    scene.activity = a;
    ui.activity = a;
    if (neurons.open) refreshNeurons();
    dirty = true;
  };
  concept.onChange = () => light();
  chat.onTab = (word) => { concept.active = word; light(); };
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
  let revealing: { show: (s: Step) => void; at: Step | undefined } | null = null; // the map lit as far as the pulse has gone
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
  chat.onStep = (answer: Answer | null, pass, step) => {
    passShown = !!(answer && pass && step);
    if (answer && pass && step) {
      // The map shows the pass as far as `s`: lit, veiled and outlined there.
      const show = (s: Step) => {
        stepped.setPass(pass, step, s);
        const at = targets.pass(pass.order, s);
        overlay.veil = at.veil;
        overlay.current = at.current;
        overlay.route = { order: pass.order, step: s, activity: stepped };
        dirty = true;
      };
      revealing = null;
      const where = targets.pass(pass.order, step);
      // The token being read, in the embedding; the likeliest next tokens, in the unembedding.
      const ended = step.index >= pass.order.length, reading = answer.tokens[answer.tokens.length - 1 - (ended ? 1 : 0)];
      const lens = [...answer.record!.lens].reverse().find((l) => l.top.length);
      overlay.rows = [
        ...(embedding && reading ? [{ tensor: embedding.tensor, row: reading[2], text: `reads “${shown(reading[0])}”`, t: 0.6 }] : []),
        ...(unembedding && lens && step.index >= 0 ? lens.top.filter(([, p], k) => k === 0 || p >= 0.02).slice(0, 3).map(([w, p, id]) => ({ tensor: unembedding.tensor, row: id, text: `“${shown(w)}” ${Math.round(p * 100)}%`, t: 0.3 + 0.7 * p })) : []),
      ];
      // How much each part of the current layer's matrices carried: asked for once per stop.
      const key = `${answer.pass}:${step.index}:${step.sub}:${answer.tokens.length}`;
      let flowIn: Promise<unknown> = Promise.resolve();
      if (step.index >= 0 && step.index < pass.order.length && key !== flowAt) {
        flowAt = key;
        flowIn = fetch(`/api/flow?index=${step.index}`).then((r) => r.json()).then((maps: Flow) => {
          if (flowAt === key) { stepped.setFlow(pass.order[step.index], maps); dirty = true; } // unless the pass moved on meanwhile
        });
      }
      // The pass travels from where it last stood to here: a pulse runs along the way (not when looking back).
      const from = stood && stood.pass === answer.pass ? stood.step : { index: -1, sub: 3 };
      if (!stood || stood.pass !== answer.pass || from.index < step.index || (from.index === step.index && from.sub < step.sub)) {
        // It starts at the row of the token read and ends at the row of the token about to be chosen.
        const rowAt = (r: { tensor: string; row: number } | undefined): At | undefined => {
          const p = r && layout.placed.find((q) => q.tensor === r.tensor), piece = p?.pieces.find((q) => r!.row >= q.r0 && r!.row < q.r1);
          if (!p || !piece) return undefined;
          const [x, y, w, h] = regionRect(p, piece, r!.row, r!.row + 1, 0, p.cols);
          return { x: x + w / 2, y: y + h / 2, g: p.group };
        };
        const ends = {
          start: rowAt(embedding && reading ? { tensor: embedding.tensor, row: reading[2] } : undefined),
          end: rowAt(unembedding && lens?.top[0] ? { tensor: unembedding.tensor, row: lens.top[0][2] } : undefined),
        };
        // It waits for the flow maps, which say where in each matrix the signal went, but not long; meanwhile and
        // while it runs, the map stays lit only as far as the pulse has gone.
        overlay.pulse = null;
        show(from);
        const launch = () => {
          if (stood?.step !== step) return;
          stepped.setPass(pass, step); // the route reads the whole step: which units fired, the stream they read
          overlay.pulse = { hops: targets.route(pass.order, from, step, stepped, ends), start: performance.now() };
          show(from);
          revealing = { show, at: undefined };
          dirty = true;
        };
        Promise.race([flowIn, new Promise((r) => setTimeout(r, 250))]).then(launch, launch);
      } else show(step);
      stood = { pass: answer.pass, step };
      if (where.current) follow_(where.current, pass.order[step.index]);
    } else {
      overlay.veil = [];
      overlay.current = null;
      overlay.route = null;
      overlay.rows = [];
      overlay.pulse = null;
      revealing = null;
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
  // A new run lights the neurons and heads that fired; the switch in the colour key turns that off and on.
  let run = 0, edits = "", litLabel = "";
  lit.addEventListener("change", light);
  // The colour key, grown out of its button in the top bar.
  const key = new Glass($("#key"), () => $("#key-open"), undefined, false);
  $("#key-open").addEventListener("click", () => {
    const r = $("#key-open").getBoundingClientRect();
    key.panel.style.left = `${Math.max(12, r.right - 300)}px`; // under the button, right edges level
    key.show(!key.shown);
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
      lit.checked = true;
      light();
    }
  });
  space.controls.addEventListener("change", () => { dirty = true; });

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
  const setMode = (m: "2" | "3" | "n", onto?: Rect) => { // onto: a part for the flat map to land on
    neurons.show(m === "n");
    if (m === "n") refreshNeurons();
    if (m === "3") space.to3D(); else if (m === "2") space.to2D(onto);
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
    focused = null;
    dirty = true;
  }, { passive: false });

  // Pointing: the part under the pointer, at the level the zoom suits, is outlined (see aim.ts). A click flies to
  // a module, in 2D; on a weight, a line of weights, a unit or a matrix it opens the editor. A drag pans, unless
  // it starts on the weight being edited: then it sets its value.
  let drag: { x: number; y: number } | null = null;
  let moved = 0, aim: Aim | null = null;
  let focused: Frame | null = null; // the module a click flew to: its parts are pointed at next
  const point = (x: number, y: number) => {
    aim = drag ? aim : aimAt(layout, space, x, y, focused);
    overlay.hover = aim && !(editor.target && aim.kind !== "part" && sameTarget(aim)) ? aimRect(aim) : null;
    gl.style.cursor = aim ? "pointer" : "";
  };
  const sameTarget = (a: Aim) => JSON.stringify(aimRect(a)) === JSON.stringify(aimRect(editor.target!));
  gl.addEventListener("pointerdown", (e) => {
    moved = 0;
    if (editor.grabWeight(aim, e)) return;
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
    point(e.clientX, e.clientY);
    dirty = true;
  });
  gl.addEventListener("pointerup", (e) => {
    drag = null;
    gl.classList.remove("dragging");
    dirty = true;
    if (moved >= 3) { focused = null; return; } // a drag: the view is the user's now
    chat.show(false); // a click: the sheet folds away
    overlay.selected = null;
    if (!aim) { editor.hide(); return; }
    if (aim.kind === "part") {
      editor.hide();
      const f = aim.frame;
      if (space.mode === "2d") space.fly(f, f.group);
      else setMode("2", f); // the tower lays flat onto it
      focused = f;
    } else editor.open(aim, e.clientX, e.clientY);
  });
  gl.addEventListener("pointercancel", () => { drag = null; gl.classList.remove("dragging"); });
  gl.addEventListener("pointerleave", () => { pointer = null; overlay.hover = null; dirty = true; });

  addEventListener("keydown", (e) => {
    if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return;
    if (e.key === "0") { space.home(); focused = null; }
    else if (e.key === "2" || e.key === "3") setMode(e.key);
    else if (e.key === "Escape") {
      // Out: the innermost module around the centre that framing would shrink.
      const f = space.focus();
      const out = framesAt(layout, f.x, f.y).reverse().find((fr) => space.closer(fr) < 0.87);
      if (out) space.fly(out, out.group); else space.home();
      focused = out ?? null;
    } else if (space.mode === "2d" && (e.key === "+" || e.key === "=")) view.zoomAt(view.width / 2, view.height / 2, 2);
    else if (space.mode === "2d" && e.key === "-") view.zoomAt(view.width / 2, view.height / 2, 0.5);
    else return;
    dirty = true;
  });

  /* ---------- frames ---------- */

  let last = performance.now(), drawn = 0;
  const loop = (now: number) => {
    const moving = space.update(Math.min(0.05, (now - last) / 1000));
    if (moving && pointer && !drag) point(pointer.x, pointer.y); // the map moved under a still pointer
    last = now;
    if (revealing && stood) { // light each part as the pulse reaches it, and all of the step once it is over
      const r = overlay.reached();
      if (r === null) { revealing.show(stood.step); revealing = null; } else if (r && r !== revealing.at) { revealing.at = r; revealing.show(r); }
    }
    if (moving || dirty || overlay.animating || scene.animating || ((arrived || scene.fading) && now - drawn > 80)) {
      dirty = arrived = false;
      drawn = now;
      overlay.target = editor.target ? aimRect(editor.target) : null;
      scene.draw(space);
      overlay.draw(space);
      ui.hover(space.width, space.height, pointer?.x ?? 0, pointer?.y ?? 0, pointer && !drag ? space.pick(pointer.x, pointer.y) : null);
    }
    requestAnimationFrame(loop);
  };
  requestAnimationFrame(loop);
  ui.progress();
  watchState();
}

start();
