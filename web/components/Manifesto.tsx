"use client";

import { motion, useScroll, useTransform, type MotionValue } from "motion/react";
import { useRef } from "react";

const TEXT =
  "The retina is the only place in the body where living blood vessels and nerve tissue can be photographed in seconds, without a needle. Every heartbeat, every year of blood pressure and blood sugar leaves a trace there.";

function Word({ word, range, progress }: { word: string; range: [number, number]; progress: MotionValue<number> }) {
  const opacity = useTransform(progress, range, [0.12, 1]);
  const blur = useTransform(progress, range, ["blur(6px)", "blur(0px)"]);
  return (
    <motion.span style={{ opacity, filter: blur }} className="mr-[0.25em] inline-block">
      {word}
    </motion.span>
  );
}

export function Marquee() {
  const items = ["RETFound foundation model", "AutoMorph vessel segmentation", "BRSET · Brazil", "ODIR-5K · China",
    "Healthy-only training", "Bias-corrected age gap", "Occlusion explainability", "Normative vessel z-scores"]; // prettier-ignore
  return (
    <div className="relative overflow-hidden border-y hairline py-5">
      <div className="marquee-track flex w-max gap-12 whitespace-nowrap font-mono text-[12px] uppercase tracking-[0.25em] text-dim">
        {[...items, ...items].map((t, i) => (
          <span key={i} className="flex items-center gap-12">
            {t} <span className="h-1 w-1 rounded-full bg-ember/70" />
          </span>
        ))}
      </div>
      <div className="pointer-events-none absolute inset-y-0 left-0 w-32 bg-gradient-to-r from-void" />
      <div className="pointer-events-none absolute inset-y-0 right-0 w-32 bg-gradient-to-l from-void" />
    </div>
  );
}

export default function Manifesto() {
  const ref = useRef<HTMLDivElement>(null);
  const { scrollYProgress } = useScroll({ target: ref, offset: ["start 60%", "end end"] });
  const words = TEXT.split(" ");
  const fade = useTransform(scrollYProgress, [0.72, 0.9], [1, 0]);
  const scale = useTransform(scrollYProgress, [0.6, 0.92], [1, 1.25]);
  return (
    <section ref={ref} data-act="Dive" className="relative h-[220vh]">
      <motion.div style={{ opacity: fade, scale }} className="sticky top-0 flex h-[100svh] items-center">
        <div className="pointer-events-none absolute inset-0 bg-[radial-gradient(ellipse_at_center,rgba(5,6,10,0.72)_0%,rgba(5,6,10,0.35)_55%,transparent_80%)]" />
        <div className="relative mx-auto max-w-5xl px-6 text-center">
          <p className="mb-10 font-mono text-[11px] uppercase tracking-[0.3em] text-ember">The window</p>
          <p className="font-display text-[clamp(2rem,4.6vw,3.9rem)] leading-[1.12] tracking-[-0.01em] [text-shadow:0_2px_30px_rgba(0,0,0,0.8)]">
            {words.map((w, i) => (
              <Word key={i} word={w} progress={scrollYProgress} range={[(i / words.length) * 0.55, ((i + 1) / words.length) * 0.55]} />
            ))}
          </p>
          <p className="mx-auto mt-12 max-w-xl text-mute [text-shadow:0_2px_20px_rgba(0,0,0,0.9)]">
            Deep learning can read that trace as a <span className="text-ink">retinal age</span>. When the retina looks
            older than the person, the difference (the <span className="text-ink">retinal age gap</span>) has been linked
            to cardiovascular disease and mortality in large studies.
          </p>
        </div>
      </motion.div>
    </section>
  );
}
