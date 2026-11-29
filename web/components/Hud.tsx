"use client";

import { useEffect, useRef } from "react";
import { ACTS, startStory, story } from "@/lib/story";

/** Cinematic overlay: corner brackets, current act, a scroll "timecode" and a chapter rail. */
export default function Hud() {
  const act = useRef<HTMLSpanElement>(null);
  const num = useRef<HTMLSpanElement>(null);
  const code = useRef<HTMLSpanElement>(null);
  const fill = useRef<HTMLSpanElement>(null);
  const dots = useRef<(HTMLSpanElement | null)[]>([]);

  useEffect(() => {
    startStory();
    let id = 0;
    let last = -1;
    const tick = () => {
      const t = story.t;
      const k = Math.min(ACTS.length - 1, Math.floor(t + 0.15));
      if (k !== last) {
        last = k;
        if (act.current) {
          act.current.animate([{ opacity: 0, transform: "translateY(8px)" }, { opacity: 1, transform: "none" }], { duration: 500, easing: "cubic-bezier(.22,1,.36,1)" });
          act.current.textContent = ACTS[k];
        }
        if (num.current) num.current.textContent = String(k + 1).padStart(2, "0");
        dots.current.forEach((d, i) => d?.classList.toggle("hud-on", i <= k));
      }
      if (code.current) {
        const s = t * 7.3;
        const mm = Math.floor(s / 60), ss = Math.floor(s % 60), ff = Math.floor((s % 1) * 24); // prettier-ignore
        code.current.textContent = `${String(mm).padStart(2, "0")}:${String(ss).padStart(2, "0")}:${String(ff).padStart(2, "0")}`;
      }
      if (fill.current) fill.current.style.transform = `scaleY(${Math.min(1, t / (ACTS.length - 1))})`;
      id = requestAnimationFrame(tick);
    };
    id = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(id);
  }, []);

  return (
    <div aria-hidden className="pointer-events-none fixed inset-0 z-40 hidden font-mono text-[10px] uppercase tracking-[0.28em] text-dim md:block">
      {/* corner brackets */}
      <span className="absolute left-5 top-5 h-5 w-5 border-l border-t border-white/15" />
      <span className="absolute right-5 top-5 h-5 w-5 border-r border-t border-white/15" />
      <span className="absolute bottom-5 left-5 h-5 w-5 border-b border-l border-white/15" />
      <span className="absolute bottom-5 right-5 h-5 w-5 border-b border-r border-white/15" />

      <div className="absolute bottom-9 left-10 flex items-center gap-3">
        <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-ember" />
        <span ref={num} className="text-ink">01</span>
        <span className="h-px w-6 bg-white/20" />
        <span ref={act} className="text-mute">Eye</span>
      </div>
      <div className="absolute bottom-9 right-10 flex items-center gap-3">
        <span>rec</span>
        <span ref={code} className="tabular-nums text-mute">00:00:00</span>
      </div>

      {/* chapter rail */}
      <div className="absolute right-9 top-1/2 flex -translate-y-1/2 flex-col items-center gap-0">
        <span className="relative h-56 w-px bg-white/10">
          <span ref={fill} className="absolute inset-0 origin-top bg-gradient-to-b from-amber via-ember to-blood" style={{ transform: "scaleY(0)" }} />
          {ACTS.map((a, i) => (
            <span
              key={a}
              ref={(el) => { dots.current[i] = el; }} // prettier-ignore
              className="hud-dot absolute left-1/2 h-1.5 w-1.5 -translate-x-1/2 rounded-full border border-white/25 bg-void"
              style={{ top: `calc(${(i / (ACTS.length - 1)) * 100}% - 3px)` }}
            />
          ))}
        </span>
      </div>
    </div>
  );
}
