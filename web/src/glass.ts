// Panels grow out of the control that opens them and shrink back into it, as one piece of glass, and close by
// themselves: on Escape, or on a click elsewhere (`outside` narrows which clicks count).

const EASE = "cubic-bezier(0.32, 0.72, 0, 1)"; // fast out, long settle
const still = matchMedia("(prefers-reduced-motion: reduce)");
const open = new Set<Glass>();

export class Glass {
  private moving: Animation | null = null;
  onToggle: (on: boolean) => void = () => {};

  /** `covers`: the panel lies over its control, which then hides; a panel beside it leaves it be. */
  constructor(readonly panel: HTMLElement, private from: () => HTMLElement, private outside: (e: PointerEvent) => boolean = () => true, private covers = true) {}

  get shown(): boolean { return !this.panel.hidden; }

  /** Whether a click lands away from the panel and its control, where it should close it. */
  away(e: PointerEvent): boolean {
    const t = e.target as Node;
    return !this.panel.contains(t) && !this.from().contains(t) && this.outside(e);
  }

  show(on: boolean): void {
    if (on === this.shown && !this.moving) return;
    const trigger = this.from();
    this.moving?.cancel();
    if (on) { this.panel.hidden = false; open.add(this); } else open.delete(this);
    // The trigger's rectangle, inside the panel, as a clip: the panel grows from it, or shrinks into it. The
    // trigger steps back while the panel is out, so it is measured where it stands with the panel closed.
    const at = on ? trigger.getBoundingClientRect() : null;
    if (this.covers) trigger.classList.toggle("lifted", on);
    this.onToggle(on);
    if (still.matches) { this.panel.hidden = !on; return; }
    const a = at ?? trigger.getBoundingClientRect(), b = this.panel.getBoundingClientRect();
    const radius = parseFloat(getComputedStyle(this.panel).borderRadius) || 18;
    const seed = `inset(${a.top - b.top}px ${b.right - a.right}px ${b.bottom - a.bottom}px ${a.left - b.left}px round ${Math.min(a.height, a.width) / 2}px)`;
    const full = `inset(0px 0px 0px 0px round ${radius}px)`;
    this.moving = this.panel.animate(
      [{ clipPath: seed, opacity: 0.4 }, { clipPath: full, opacity: 1 }],
      { duration: on ? 420 : 260, easing: on ? EASE : "cubic-bezier(0.4, 0, 0.2, 1)", direction: on ? "normal" : "reverse" },
    );
    this.moving.onfinish = () => { this.moving = null; if (!on) this.panel.hidden = true; };
  }
}

addEventListener("pointerdown", (e) => {
  for (const g of [...open]) if (g.away(e)) g.show(false);
}, true);
addEventListener("keydown", (e) => {
  if (e.key !== "Escape" || !open.size) return;
  [...open].at(-1)!.show(false); // the latest first
  (document.activeElement as HTMLElement | null)?.blur();
  e.stopPropagation(); // not also a step out on the map
}, true);
