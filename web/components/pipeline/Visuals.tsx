"use client";

import { motion } from "motion/react";
import { useMemo } from "react";
import { DISC, FOVEA, generateVessels } from "../three/vessels";

const S = 400; // svg size
const toSvg = ([x, y]: [number, number]) => [S / 2 + x * (S / 2 - 8), S / 2 - y * (S / 2 - 8)];

function useVesselPaths(depth = 6) {
  return useMemo(
    () =>
      generateVessels(7, depth).map((b) => ({
        d: "M" + b.points.map((p) => toSvg(p).map((v) => v.toFixed(1)).join(",")).join("L"),
        w: 0.6 + ((b.w0 + b.w1) / 2) * 2.4,
        kind: b.kind,
        t: b.t0,
      })),
    [depth],
  );
}

export function FundusSvg({ heat = false, draw = true }: { heat?: boolean; draw?: boolean }) {
  const paths = useVesselPaths(6);
  const [dx, dy] = toSvg(DISC);
  const [fx, fy] = toSvg(FOVEA);
  return (
    <svg viewBox={`0 0 ${S} ${S}`} className="h-full w-full">
      <defs>
        <radialGradient id="fundus" cx="50%" cy="50%" r="50%">
          <stop offset="0%" stopColor="#a8401a" />
          <stop offset="70%" stopColor="#5a1a0c" />
          <stop offset="100%" stopColor="#1a0604" />
        </radialGradient>
        <radialGradient id="disc">
          <stop offset="0%" stopColor="#fff2cf" />
          <stop offset="60%" stopColor="#ffb878" stopOpacity="0.8" />
          <stop offset="100%" stopColor="#ff8a4c" stopOpacity="0" />
        </radialGradient>
        <radialGradient id="heat">
          <stop offset="0%" stopColor="#ff3b2f" stopOpacity="0.85" />
          <stop offset="100%" stopColor="#ff3b2f" stopOpacity="0" />
        </radialGradient>
        <clipPath id="eye">
          <circle cx={S / 2} cy={S / 2} r={S / 2 - 8} />
        </clipPath>
      </defs>
      <circle cx={S / 2} cy={S / 2} r={S / 2 - 8} fill="url(#fundus)" />
      <circle cx={fx} cy={fy} r={34} fill="#2a0905" opacity={0.55} />
      <g clipPath="url(#eye)">
        {paths.map((p, i) => (
          <motion.path
            key={i}
            d={p.d}
            fill="none"
            stroke={p.kind === 0 ? "#ff6a3d" : "#b3182a"}
            strokeWidth={p.w}
            strokeLinecap="round"
            initial={draw ? { pathLength: 0, opacity: 0 } : false}
            animate={{ pathLength: 1, opacity: 0.95 }}
            transition={{ duration: 0.9, delay: draw ? p.t * 1.6 : 0, ease: "easeOut" }}
          />
        ))}
        {heat &&
          [[0.32, 0.42, 70], [0.3, -0.4, 60], [-0.36, 0.03, 50], [0.62, 0.05, 45]].map(([x, y, r], i) => {
            const [cx, cy] = toSvg([x, y]);
            return (
              <motion.circle key={i} cx={cx} cy={cy} r={r} fill="url(#heat)" style={{ mixBlendMode: "screen" }}
                initial={{ opacity: 0, scale: 0.4 }} animate={{ opacity: 1, scale: 1 }}
                transition={{ duration: 1.2, delay: 0.3 + i * 0.2 }} /> // prettier-ignore
            );
          })}
      </g>
      <circle cx={dx} cy={dy} r={26} fill="url(#disc)" />
      <circle cx={S / 2} cy={S / 2} r={S / 2 - 8} fill="none" stroke="#ff8a4c" strokeOpacity={0.25} />
    </svg>
  );
}

export function EmbeddingGrid() {
  const cells = useMemo(() => Array.from({ length: 1024 }, (_, i) => (Math.sin(i * 12.9898) * 43758.5453) % 1), []);
  return (
    <div className="grid h-full w-full grid-cols-32 gap-[2px] p-2" style={{ gridTemplateColumns: "repeat(32, minmax(0, 1fr))" }}>
      {cells.map((v, i) => {
        const a = Math.abs(v);
        return (
          <motion.span
            key={i}
            className="aspect-square rounded-[2px]"
            style={{ background: v > 0 ? `rgba(255,106,61,${0.15 + a * 0.85})` : `rgba(111,227,255,${0.1 + a * 0.6})` }}
            initial={{ opacity: 0, scale: 0.3 }}
            animate={{ opacity: [0, 1, 0.75, 1], scale: 1 }}
            transition={{ duration: 1.4, delay: (i % 32) * 0.02 + Math.floor(i / 32) * 0.012 }}
          />
        );
      })}
    </div>
  );
}

export function AgeDial({ label = "retinal age" }: { label?: string }) {
  const r = 150;
  const c = 2 * Math.PI * r;
  return (
    <div className="relative grid h-full w-full place-items-center">
      <svg viewBox="0 0 400 400" className="absolute inset-0 h-full w-full -rotate-90">
        <circle cx="200" cy="200" r={r} fill="none" stroke="#1d2030" strokeWidth="14" />
        <motion.circle cx="200" cy="200" r={r} fill="none" stroke="url(#dialg)" strokeWidth="14" strokeLinecap="round"
          strokeDasharray={c} initial={{ strokeDashoffset: c }} animate={{ strokeDashoffset: c * 0.38 }}
          transition={{ duration: 1.8, ease: [0.22, 1, 0.36, 1] }} /> {/* prettier-ignore */}
        <defs>
          <linearGradient id="dialg">
            <stop offset="0%" stopColor="#ffb547" />
            <stop offset="100%" stopColor="#e0352b" />
          </linearGradient>
        </defs>
        {Array.from({ length: 60 }, (_, i) => (
          <line key={i} x1="200" y1="28" x2="200" y2={i % 5 ? "36" : "44"} stroke="#5c5a66" strokeWidth="1.5" transform={`rotate(${i * 6} 200 200)`} />
        ))}
      </svg>
      <div className="text-center">
        <p className="font-mono text-[11px] uppercase tracking-[0.3em] text-mute">{label}</p>
        <p className="mt-2 font-display text-5xl md:text-7xl">
          ? <span className="text-xl text-mute md:text-3xl">years</span>
        </p>
        <p className="mx-auto mt-2 max-w-[60%] font-mono text-[10px] text-dim md:text-[11px]">learned from healthy eyes only</p>
      </div>
    </div>
  );
}

function lcg(seed: number) {
  let s = seed;
  return () => (s = (s * 16807) % 2147483647) / 2147483647;
}

/** Illustration of regression-to-the-mean bias and its correction (not real data). */
export function BiasScatter() {
  const pts = useMemo(() => {
    const rnd = lcg(3);
    return Array.from({ length: 90 }, () => {
      const age = 20 + rnd() * 60;
      const noise = (rnd() + rnd() + rnd() - 1.5) * 9;
      return { age, before: -0.35 * (age - 50) + noise, after: noise };
    });
  }, []);
  const x = (a: number) => 40 + ((a - 20) / 60) * 330;
  const y = (g: number) => 200 - g * 5.5;
  return (
    <svg viewBox="0 0 400 400" className="h-full w-full">
      <line x1="40" x2="370" y1="200" y2="200" stroke="#5c5a66" strokeDasharray="4 6" />
      <text x="372" y="196" textAnchor="end" fill="#5c5a66" fontSize="11" fontFamily="monospace">gap = 0</text>
      <text x="40" y="380" fill="#5c5a66" fontSize="11" fontFamily="monospace">young</text>
      <text x="370" y="380" textAnchor="end" fill="#5c5a66" fontSize="11" fontFamily="monospace">old</text>
      {pts.map((p, i) => (
        <motion.circle key={i} r="4.5" fill="#6fe3ff" fillOpacity="0.8" cx={x(p.age)}
          initial={{ cy: y(p.before) }} animate={{ cy: [y(p.before), y(p.before), y(p.after)] }}
          transition={{ duration: 2.4, times: [0, 0.4, 1], ease: "easeInOut" }} /> // prettier-ignore
      ))}
      <motion.line x1={x(20)} x2={x(80)} stroke="#ff5a1f" strokeWidth="2.5"
        initial={{ y1: y(10.5), y2: y(-10.5) }} animate={{ y1: [y(10.5), y(10.5), y(0)], y2: [y(-10.5), y(-10.5), y(0)] }}
        transition={{ duration: 2.4, times: [0, 0.4, 1], ease: "easeInOut" }} /> {/* prettier-ignore */}
    </svg>
  );
}

export function BiomarkerBars() {
  const rows = ["Artery width", "Vessel density", "Fractal dimension", "Tortuosity", "Vein width"];
  const vals = [-0.8, -0.5, -0.35, 0.45, 0.2];
  return (
    <div className="flex h-full w-full flex-col justify-center gap-4 px-4">
      {rows.map((r, i) => (
        <div key={r} className="grid grid-cols-[130px_1fr] items-center gap-3 text-[12px] text-mute">
          <span>{r}</span>
          <div className="relative h-2.5 rounded-full bg-white/5">
            <span className="absolute left-1/2 top-[-4px] h-[18px] w-px bg-white/20" />
            <motion.span
              className={`absolute top-0 h-full rounded-full ${vals[i] < 0 ? "bg-ice" : "bg-ember"}`}
              style={vals[i] < 0 ? { right: "50%" } : { left: "50%" }}
              initial={{ width: 0 }}
              animate={{ width: `${Math.abs(vals[i]) * 50}%` }}
              transition={{ duration: 1.1, delay: 0.2 + i * 0.12, ease: [0.22, 1, 0.36, 1] }}
            />
          </div>
        </div>
      ))}
    </div>
  );
}
