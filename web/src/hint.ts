// Quick labels: a control with a title shows it at once in a small label beside it, in place of the browser's
// slow tooltip. Labels sit right of the tools rail, below things in the top half of the screen, above the rest.
// Once one has shown, the next comes without delay, as you run along a row of controls.

const label = document.createElement("div");
label.id = "hint";
label.hidden = true;
document.body.append(label);

let on: HTMLElement | null = null, timer = 0, warm = 0;

function show(el: HTMLElement): void {
  if (!el.isConnected || !el.dataset.hint) return;
  label.textContent = el.dataset.hint;
  label.hidden = false;
  const r = el.getBoundingClientRect(), l = label.getBoundingClientRect(), gap = 8;
  let x: number, y: number;
  if (el.closest("#tools .rail")) { x = r.right + gap + 4; y = r.top + (r.height - l.height) / 2; }
  else {
    x = r.left + (r.width - l.width) / 2;
    y = r.top + r.height / 2 < innerHeight / 2 ? r.bottom + gap : r.top - l.height - gap;
  }
  label.style.left = `${Math.max(8, Math.min(x, innerWidth - l.width - 8))}px`;
  label.style.top = `${Math.max(8, Math.min(y, innerHeight - l.height - 8))}px`;
}

function hide(): void {
  clearTimeout(timer);
  if (!label.hidden) warm = performance.now();
  label.hidden = true;
  on = null;
}

addEventListener("pointerover", (e) => {
  const el = (e.target as Element).closest<HTMLElement>("[title], [data-hint]");
  if (el === on) return;
  hide();
  if (!el) return;
  if (el.title) { el.dataset.hint = el.title; el.removeAttribute("title"); } // ours instead of the browser's
  on = el;
  timer = setTimeout(() => show(el), performance.now() - warm < 400 ? 0 : 350);
});
addEventListener("pointerdown", hide, true);
addEventListener("keydown", hide, true);
addEventListener("blur", hide);
