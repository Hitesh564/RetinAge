"use client";

import { AnimatePresence, motion, useMotionValueEvent, useScroll } from "motion/react";
import { useRef, useState } from "react";
import { AgeDial, BiasScatter, BiomarkerBars, EmbeddingGrid, FundusSvg } from "./pipeline/Visuals";

type Step = { k: string; title: string; body: string; tag: string; visual: React.ReactNode; note?: string };

export default function Pipeline({ healthyPatients }: { healthyPatients: number | null }) {
  const steps: Step[] = [
    {
      k: "01", tag: "Capture", title: "One photograph of the back of the eye",
      body: "A standard colour fundus photo, the same image an optometrist takes in a routine check. No dilation drops, no blood test.",
      visual: <FundusSvg />,
    },
    {
      k: "02", tag: "Encode", title: "A retina foundation model reads it",
      body: "RETFound, a vision transformer pre-trained on about 900,000 colour fundus photos, turns the photo into 1,024 numbers that describe vessels, optic disc, texture and pigment. We keep it frozen: no fine-tuning, no overfitting.",
      visual: <EmbeddingGrid />,
    },
    {
      k: "03", tag: "Estimate", title: "Compared with how healthy eyes age",
      body: `A ridge model maps those numbers to age. It is trained only on healthy eyes${healthyPatients ? ` (${healthyPatients.toLocaleString()} patients, split by person into train / validation / test)` : ""}, so it learns what normal aging looks like.`,
      visual: <AgeDial />,
    },
    {
      k: "04", tag: "Correct", title: "The bias every age model has, removed",
      body: "Age models over-estimate young eyes and under-estimate old ones. We fit that tilt on held-out healthy eyes and subtract it, so the retinal age gap means the same thing at 25 and at 75.",
      visual: <BiasScatter />, note: "illustration",
    },
    {
      k: "05", tag: "Explain", title: "And shows why",
      body: "Occlusion maps show which regions make an eye look older. AutoMorph measures 12 vessel biomarkers (width, density, tortuosity, fractal dimension, artery-to-vein ratio) and compares each with healthy norms.",
      visual: (
        <div className="grid h-full w-full grid-rows-[1.4fr_1fr] gap-2">
          <FundusSvg heat draw={false} />
          <BiomarkerBars />
        </div>
      ),
      note: "illustration",
    },
  ]; // prettier-ignore

  const ref = useRef<HTMLDivElement>(null);
  const { scrollYProgress } = useScroll({ target: ref, offset: ["start start", "end end"] });
  const [active, setActive] = useState(0);
  useMotionValueEvent(scrollYProgress, "change", (p) => setActive(Math.min(steps.length - 1, Math.floor(p * steps.length))));

  return (
    <section id="pipeline" ref={ref} className="relative" style={{ height: `${steps.length * 90}vh` }}>
      <div className="sticky top-0 flex h-screen items-center overflow-hidden">
        <div className="pointer-events-none absolute left-1/2 top-1/2 h-[70vmin] w-[70vmin] -translate-x-1/4 -translate-y-1/2 rounded-full bg-ember/10 blur-[120px]" />
        <div className="relative mx-auto grid w-full max-w-6xl grid-cols-1 items-center gap-5 px-6 md:grid-cols-[1fr_1.05fr] md:gap-12">
          <div>
            <p className="mb-4 font-mono text-[11px] uppercase tracking-[0.3em] text-ember md:mb-8">How it works</p>
            <ol className="space-y-1">
              {steps.map((s, i) => (
                <li key={s.k} className="relative pl-6">
                  <span className={`absolute left-0 top-2 h-[calc(100%-8px)] w-px transition-colors duration-500 ${i === active ? "bg-ember" : "bg-white/10"}`} />
                  <p className={`font-mono text-[11px] tracking-[0.2em] transition-colors duration-500 ${i === active ? "text-ember" : "text-dim"}`}>
                    {s.k} · {s.tag.toUpperCase()}
                  </p>
                  <motion.div initial={false} animate={{ height: i === active ? "auto" : 0, opacity: i === active ? 1 : 0 }}
                    transition={{ duration: 0.6, ease: [0.22, 1, 0.36, 1] }} className="overflow-hidden"> {/* prettier-ignore */}
                    <h3 className="mt-2 font-display text-[clamp(1.6rem,3vw,2.6rem)] leading-tight">{s.title}</h3>
                    <p className="mt-3 max-w-md pb-4 text-[14px] leading-relaxed text-mute md:pb-6 md:text-base">{s.body}</p>
                  </motion.div>
                </li>
              ))}
            </ol>
          </div>
          <div className="relative aspect-square w-full max-w-[min(520px,42svh)] justify-self-center md:max-w-[520px]">
            <div className="glass absolute inset-0 rounded-[28px]" />
            <AnimatePresence mode="wait">
              <motion.div
                key={active}
                initial={{ opacity: 0, scale: 0.94, filter: "blur(10px)" }}
                animate={{ opacity: 1, scale: 1, filter: "blur(0px)" }}
                exit={{ opacity: 0, scale: 1.04, filter: "blur(10px)" }}
                transition={{ duration: 0.55, ease: [0.22, 1, 0.36, 1] }}
                className="absolute inset-6"
              >
                {steps[active].visual}
              </motion.div>
            </AnimatePresence>
            {steps[active].note && (
              <span className="absolute bottom-3 right-4 font-mono text-[10px] uppercase tracking-[0.2em] text-dim">{steps[active].note}</span>
            )}
            <span className="absolute left-4 top-3 font-mono text-[10px] tracking-[0.2em] text-dim">
              {String(active + 1).padStart(2, "0")} / {String(steps.length).padStart(2, "0")}
            </span>
          </div>
        </div>
      </div>
    </section>
  );
}
