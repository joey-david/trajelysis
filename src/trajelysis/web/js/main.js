// Trajelysis viewer: one page at a time. The hash names the page, so each has its own link:
//   #/<run>/<page>                    a run's summary, a figure or table, or its problems
//   #/<run>/problem/<item>/<k>/<view> one trace of one problem
//   #/all/<page>                      a comparison across runs
// The contents rail lists the pages; findings are framed the same way, with the finding as the heading.

import { ALL_PAGES, RUN_PAGES } from "./figures.js";
import { renderProblem, renderProblems } from "./problems.js";
import { dollarMath, escapeHtml, json, loadIndex, pageKeys, runLabel, setKeys, typeset } from "./util.js";

const PROBLEMS = { id: "problems", group: "Data", rail: "Problems", render: renderProblems };
let runs = [];
let lastRun = null;  // the run the rail shows while a comparison is open
let shown = "";      // the page on screen, to keep the scroll position when only the view within it changes

// "Figure 2", "Table 1": numbered in order of appearance; comparisons carry a C.
function numbering(pages, prefix = "") {
  const count = { figure: 0, table: 0 }, out = new Map();
  for (const p of pages) if (p.kind) out.set(p, `${p.kind === "figure" ? "Figure" : "Table"} ${prefix}${++count[p.kind]}`);
  return out;
}

const runPages = (ctx) => [...RUN_PAGES, PROBLEMS].filter((p) => !p.has || p.has(ctx));

function drawContents(scope, page, pages, numbers, allPages, allNumbers) {
  const link = (href, p, n, current) => `<a href="${href}"${current ? ' aria-current="page"' : ""}>${n
    ? `<span class="n">${n.replace(/^Figure /, "Fig. ").replace(/^Table /, "Tab. ")}</span><span>${p.rail}</span>` : `<span class="whole">${p.rail}</span>`}</a>`;
  const groups = [];
  for (const p of pages) {
    const name = p.group ?? "Findings";
    if (groups.at(-1)?.[0] !== name) groups.push([name, []]);
    groups.at(-1)[1].push(link(`#/${lastRun}/${p.id}`, p, numbers.get(p), scope !== "all" && (p.id === page || (p === PROBLEMS && page === "problem"))));
  }
  if (allPages.length) groups.push(["All runs", allPages.map((p) => link(`#/all/${p.id}`, p, allNumbers.get(p), scope === "all" && p.id === page))]);
  document.getElementById("contents").innerHTML = groups.map(([name, links]) => `<h2>${name}</h2>${links.join("")}`).join("");
}

async function framed(main, def, ctx, pages, numbers, scope) {
  const i = pages.indexOf(def);
  const caption = `<figcaption><b>${numbers.get(def)}.</b> ${def.caption(ctx)}</figcaption>`;
  const nav = (p, rel, word) => (p ? `<a class="${rel}" rel="${rel}" href="#/${scope}/${p.id}"><small>${word}</small>${escapeHtml(p.rail)}</a>` : "<span></span>");
  main.innerHTML = `
    <article class="page">
      <h1>${escapeHtml(def.title(ctx))}</h1>
      <figure class="fig ${def.kind}">${def.kind === "table" ? caption : ""}<div class="fig-body"></div>${def.kind === "figure" ? caption : ""}</figure>
      <nav class="pager" aria-label="Pages">${nav(pages[i - 1], "prev", "Previous")}${nav(pages[i + 1], "next", "Next")}</nav>
    </article>`;
  await def.draw(main.querySelector(".fig-body"), ctx);
}

async function route() {
  const main = document.getElementById("page");
  const [scope = runs[0].id, page, ...rest] = location.hash.replace(/^#\/?/, "").split("/").filter(Boolean).map(decodeURIComponent);
  setKeys({});
  document.body.classList.remove("contents-open");
  try {
    const run = runs.find((r) => r.id === (scope === "all" ? lastRun : scope)) ?? runs[0];
    lastRun = run.id;
    const ix = await loadIndex(run.id);
    const ctx = { ix, run, runs };
    const pages = runPages(ctx), numbers = numbering(pages);
    const allCtx = runs.length > 1 ? { runs, indexes: await Promise.all(runs.map((r) => loadIndex(r.id))) } : null;
    const allPages = allCtx ? ALL_PAGES.filter((p) => !p.has || p.has(allCtx)) : [], allNumbers = numbering(allPages, "C");
    drawContents(scope, page ?? "summary", pages, numbers, allPages, allNumbers);
    document.getElementById("run").value = run.id;

    if (scope === "all") {
      const def = allPages.find((p) => p.id === page) ?? allPages[0];
      await framed(main, def, allCtx, allPages, allNumbers, "all");
      document.title = `${def.rail}: Trajelysis`;
    } else if (page === "problem") {
      await renderProblem(main, ctx, rest);
      document.title = `Problem ${rest[0]}: ${runLabel(run)}`;
    } else {
      const def = pages.find((p) => p.id === page) ?? pages[0];
      if (def.render) def.render(main, { ...ctx, pages, numbers });
      else await framed(main, def, ctx, pages, numbers, run.id);
      document.title = `${def.rail}: ${runLabel(run)}`;
    }
    if (scope !== "all" && page !== "problem") typeset(main.querySelector("figcaption") ?? main, { inline: true, dollars: dollarMath(ix) });
  } catch (err) {
    console.error(err);
    main.innerHTML = `<article class="page"><h1>This page could not be drawn</h1><p class="lede">${escapeHtml(err.message)}</p></article>`;
  }
  // Scroll to the top on a new page, but not when only the trace or view within a problem changes.
  const where = location.hash.split("/").slice(0, 4).join("/");
  if (where !== shown) window.scrollTo(0, 0);
  shown = where;
}

function keys(e) {
  if (e.metaKey || e.ctrlKey || e.altKey || e.target.closest("input, select, textarea, [contenteditable]")) return;
  const own = pageKeys()[e.key];
  if (own) { e.preventDefault(); own(); return; }
  const rel = { ArrowLeft: "prev", ArrowRight: "next" }[e.key];
  const link = rel && document.querySelector(`.pager a[rel="${rel}"]`);
  if (link) { e.preventDefault(); location.hash = link.getAttribute("href"); }
}

async function start() {
  try {
    runs = await json("data/runs.json");
  } catch {
    document.getElementById("page").innerHTML = `<article class="page"><h1>No runs to show</h1>
      <p class="lede">Start the viewer with <code>trajelysis web runs/NAME</code> after <code>trajelysis analyze runs/NAME</code>.</p></article>`;
    return;
  }
  const picker = document.getElementById("run");
  picker.innerHTML = runs.map((r) => `<option value="${escapeHtml(r.id)}">${escapeHtml(runLabel(r))}</option>`).join("");
  picker.addEventListener("change", () => {
    // Stay on the same kind of page in the other run; a problem page goes back to the list.
    const [scope, page] = location.hash.replace(/^#\/?/, "").split("/");
    lastRun = picker.value;
    location.hash = `#/${picker.value}/${scope === "all" || !page ? "summary" : page === "problem" ? "problems" : page}`;
  });
  document.getElementById("contents-toggle").addEventListener("click", () => document.body.classList.toggle("contents-open"));
  window.addEventListener("hashchange", route);
  window.addEventListener("keydown", keys);
  route();
}

start();
