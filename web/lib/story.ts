/**
 * Scroll "director": turns the page scroll into one continuous story time `t`.
 *
 * Every section marked with `data-act` is one act. `t = k` when act k's top reaches 35% of the
 * viewport, and grows to `k + 1` when the next act arrives. The fixed 3D scene and the HUD read
 * `story.t` every frame, so the film is driven by scroll position, not by timers.
 */

export const ACTS = ["Eye", "Dive", "Capture", "Encode", "Estimate", "Correct", "Explain", "Results"] as const;

export const story = { t: 0, vh: 1, pointerX: 0, pointerY: 0 };

let tops: number[] = [];
let end = 1;
let started = false;

function measure() {
  const vh = window.innerHeight;
  story.vh = vh;
  const els = Array.from(document.querySelectorAll<HTMLElement>("[data-act]"));
  tops = els.map((el) => el.getBoundingClientRect().top + window.scrollY);
  if (tops.length) tops[0] = 0.35 * vh; // the hero starts "at rest"
  end = Math.max(document.documentElement.scrollHeight - vh + 0.35 * vh, (tops.at(-1) ?? 0) + 1);
}

function update() {
  if (!tops.length) return;
  const y = window.scrollY + 0.35 * story.vh;
  let k = 0;
  while (k + 1 < tops.length && y >= tops[k + 1]) k++;
  const a = tops[k];
  const b = k + 1 < tops.length ? tops[k + 1] : end;
  story.t = k + Math.min(1, Math.max(0, (y - a) / Math.max(1, b - a)));
}

/** Start listening once (idempotent). Safe to call from several components. */
export function startStory() {
  if (started || typeof window === "undefined") return;
  started = true;
  measure();
  update();
  window.addEventListener("scroll", update, { passive: true });
  window.addEventListener("resize", () => { measure(); update(); }); // prettier-ignore
  window.addEventListener("pointermove", (e) => {
    story.pointerX = (e.clientX / window.innerWidth) * 2 - 1;
    story.pointerY = -((e.clientY / window.innerHeight) * 2 - 1);
  }, { passive: true }); // prettier-ignore
  new ResizeObserver(() => { measure(); update(); }).observe(document.body); // prettier-ignore
}

/* small easing helpers shared by the scene and the HUD */
export const clamp01 = (x: number) => Math.min(1, Math.max(0, x));
export const smooth = (a: number, b: number, x: number) => {
  const u = clamp01((x - a) / (b - a));
  return u * u * (3 - 2 * u);
};
