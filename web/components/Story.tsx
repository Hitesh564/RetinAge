"use client";

import { motion } from "motion/react";
import type { SiteData } from "@/lib/data";

const ease = [0.22, 1, 0.36, 1] as const;

type Chip = { label: string; value: string };
type Step = { k: string; tag: string; title: string; body: string; chips: Chip[]; note?: string };

function Reveal({ children, delay = 0, className = "" }: { children: React.ReactNode; delay?: number; className?: string }) {
  return (
    <motion.div
      initial={{ opacity: 0, y: 40, filter: "blur(10px)" }}
      whileInView={{ opacity: 1, y: 0, filter: "blur(0px)" }}
      viewport={{ once: false, amount: 0.6 }}
      transition={{ duration: 1.1, delay, ease }}
      className={className}
    >
      {children}
    </motion.div>
  );
}

function StepSection({ s, i }: { s: Step; i: number }) {
  return (
    <section data-act={s.tag} className="relative min-h-[135vh]" id={i === 0 ? "pipeline" : undefined}>
      <div className="sticky top-0 flex h-[100svh] items-end pb-16 md:items-center md:pb-0">
        <div className="mx-auto w-full max-w-6xl px-6">
          <div className="relative max-w-[30rem]">
            <span aria-hidden className="pointer-events-none absolute -left-4 -top-24 select-none font-display text-[11rem] leading-none text-transparent [-webkit-text-stroke:1px_rgba(255,255,255,0.07)] md:-top-36 md:text-[15rem]">
              {s.k}
            </span>
            <Reveal>
              <p className="flex items-center gap-3 font-mono text-[11px] uppercase tracking-[0.3em] text-ember">
                <span className="h-px w-8 bg-ember/60" /> {s.k} · {s.tag}
              </p>
            </Reveal>
            <Reveal delay={0.08}>
              <h3 className="mt-5 font-display text-[clamp(2.1rem,4.4vw,3.6rem)] leading-[1.02] tracking-[-0.01em]">{s.title}</h3>
            </Reveal>
            <Reveal delay={0.16}>
              <p className="mt-5 text-[15px] leading-relaxed text-mute md:text-base">{s.body}</p>
            </Reveal>
            {s.chips.length > 0 && (
              <Reveal delay={0.26} className="mt-7 flex flex-wrap gap-3">
                {s.chips.map((c) => (
                  <span key={c.label} className="glass rounded-2xl px-4 py-2.5">
                    <span className="block font-mono text-[10px] uppercase tracking-[0.2em] text-dim">{c.label}</span>
                    <span className="mt-0.5 block font-display text-2xl text-ink">{c.value}</span>
                  </span>
                ))}
              </Reveal>
            )}
            {s.note && (
              <Reveal delay={0.32}>
                <p className="mt-6 font-mono text-[10px] uppercase tracking-[0.22em] text-dim">{s.note}</p>
              </Reveal>
            )}
          </div>
        </div>
      </div>
    </section>
  );
}

export default function Story({ data }: { data: SiteData }) {
  const am = data.age_model;
  const b = data.bias;
  const total = data.dataset?.total;
  const fmt = (v: number | null | undefined, d = 2) => (v == null ? "…" : v.toFixed(d));
  const del = data.deletion;
  const steps: Step[] = [
    {
      k: "01", tag: "Capture", title: "One photograph of the back of the eye",
      body: "A standard colour fundus photo, the image an optometrist takes in a routine check. It is the only place where living blood vessels can be seen without a needle.",
      chips: total ? [{ label: "Photographs", value: total.images.toLocaleString() }, { label: "Patients", value: total.patients.toLocaleString() }] : [],
    },
    {
      k: "02", tag: "Encode", title: "1,024 numbers that describe a retina",
      body: "RETFound, a vision transformer pre-trained on about 900,000 retinal photos, reads the image and returns 1,024 features: vessels, optic disc, texture, pigment. We keep it frozen, so nothing is over-fitted to our data.",
      chips: [{ label: "Features", value: "32 × 32" }, { label: "Training", value: "frozen" }],
    },
    {
      k: "03", tag: "Estimate", title: "Compared with how healthy eyes age",
      body: `A ridge model maps the features to age. It learns only from healthy eyes${total ? ` (${total.healthy_patients.toLocaleString()} patients, split by person)` : ""}, so it knows what normal aging looks like.`,
      chips: [{ label: "Error on unseen eyes", value: `${fmt(am?.test_mae)} y` }, { label: "Correlation", value: `r ${fmt(am?.test_pearson_r)}` }],
    },
    {
      k: "04", tag: "Correct", title: "The tilt every age model has, removed",
      body: "Age models over-estimate young eyes and under-estimate old ones. We measure that tilt on held-out healthy eyes and subtract it. Keep scrolling: the cloud flattens. Now a gap means the same at 25 and at 75.",
      chips: [{ label: "Bias before", value: `r ${fmt(b?.r_before)}` }, { label: "Bias after", value: `r ${fmt(b?.r_after, 3)}` }],
    },
    {
      k: "05", tag: "Explain", title: "And shows where it looks",
      body: "Occlusion hides one patch at a time and measures how the predicted age moves. AutoMorph measures 12 vessel biomarkers independently, so the explanation is not circular.",
      chips: [
        ...(del ? [{ label: "Map is faithful in", value: `${Math.round(del.pct_images_important_gt_random)}% of eyes` }] : []),
        { label: "Biomarkers", value: "12" },
      ],
      note: "Visual is illustrative · real results below",
    },
  ]; // prettier-ignore

  return (
    <>
      {steps.map((s, i) => (
        <StepSection key={s.k} s={s} i={i} />
      ))}
    </>
  );
}
