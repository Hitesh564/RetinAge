"use client";

import { AnimatePresence, motion } from "motion/react";
import { useEffect, useState } from "react";

/** Short intro: a calibration counter, then the curtain lifts onto the eye. */
export default function Preloader() {
  const [n, setN] = useState(0);
  const [done, setDone] = useState(false);

  useEffect(() => {
    const start = performance.now();
    const dur = 1500;
    let id = 0;
    const tick = (now: number) => {
      const u = Math.min(1, (now - start) / dur);
      setN(Math.round((1 - Math.pow(1 - u, 3)) * 100));
      if (u < 1) id = requestAnimationFrame(tick);
      else setTimeout(() => setDone(true), 250);
    };
    id = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(id);
  }, []);

  return (
    <AnimatePresence>
      {!done && (
        <motion.div
          key="pre"
          exit={{ clipPath: "inset(0 0 100% 0)" }}
          transition={{ duration: 1.1, ease: [0.76, 0, 0.24, 1] }}
          style={{ clipPath: "inset(0 0 0% 0)" }}
          className="fixed inset-0 z-[100] flex flex-col items-center justify-center bg-void"
        >
          <div className="relative grid h-24 w-24 place-items-center">
            <svg viewBox="0 0 100 100" className="absolute inset-0 -rotate-90">
              <circle cx="50" cy="50" r="46" fill="none" stroke="rgba(255,255,255,0.08)" strokeWidth="1" />
              <circle cx="50" cy="50" r="46" fill="none" stroke="url(#pg)" strokeWidth="1.5" strokeDasharray={289} strokeDashoffset={289 * (1 - n / 100)} strokeLinecap="round" />
              <defs>
                <linearGradient id="pg" x1="0" x2="1">
                  <stop offset="0" stopColor="#ffb547" />
                  <stop offset="1" stopColor="#e0352b" />
                </linearGradient>
              </defs>
            </svg>
            <span className="h-3 w-3 rounded-full bg-ember shadow-[0_0_30px_#ff5a1f]" style={{ transform: `scale(${0.6 + n / 120})` }} />
          </div>
          <p className="mt-8 font-display text-3xl tracking-tight">RetinAge</p>
          <p className="mt-3 font-mono text-[10px] uppercase tracking-[0.35em] text-dim">
            calibrating retina <span className="tabular-nums text-mute">{String(n).padStart(3, "0")}</span>
          </p>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
