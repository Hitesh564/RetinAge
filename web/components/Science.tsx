"use client";

import { motion } from "motion/react";

const columns = [
  {
    h: "Data",
    items: [
      "BRSET (Brazil, PhysioNet), 10,820 photographs with an age",
      "ODIR-5K (China), 7,000 photographs, mixed cameras",
      "Split by patient, never by image: healthy train / validation / test + disease pool",
      "Healthy = no eye finding, no diabetes, no hypertension, usable image",
    ],
  },
  {
    h: "Method",
    items: [
      "RETFound (Nature 2023), frozen; global-pool feature, flip averaging",
      "Ridge regression, alpha chosen by patient-grouped cross-validation",
      "Bias correction fitted on healthy validation eyes",
      "AutoMorph (TVST 2022) vessel, artery/vein and disc segmentation",
      "Normative z-scores; linear model + XGBoost/SHAP; occlusion + deletion test",
    ],
  },
  {
    h: "Limitations",
    items: [
      "Few very old healthy people, so precision is lower above 70",
      "About half of BRSET has no comorbidity record: the healthy group may include undiagnosed people",
      "AutoMorph widths are in relative units, not microns; it runs single-network on CPU here",
      "Associations, not causes. Research prototype, not a medical device",
    ],
  },
];

export default function Science() {
  return (
    <section id="science" className="mx-auto max-w-6xl px-6 py-32">
      <p className="mb-6 font-mono text-[11px] uppercase tracking-[0.3em] text-ember">Science</p>
      <h2 className="max-w-3xl font-display text-[clamp(2.2rem,4.4vw,3.8rem)] leading-[1.05]">
        Built to be checked, not just believed.
      </h2>
      <div className="mt-14 grid gap-10 border-t hairline pt-12 md:grid-cols-3">
        {columns.map((c, i) => (
          <motion.div key={c.h} initial={{ opacity: 0, y: 24 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ once: true }}
            transition={{ delay: i * 0.12, duration: 0.8 }}> {/* prettier-ignore */}
            <h3 className="font-mono text-[12px] uppercase tracking-[0.25em] text-ink">{c.h}</h3>
            <ul className="mt-5 space-y-3 text-[14px] leading-relaxed text-mute">
              {c.items.map((t) => (
                <li key={t} className="flex gap-3">
                  <span className="mt-2 h-1 w-1 shrink-0 rounded-full bg-ember/70" />
                  {t}
                </li>
              ))}
            </ul>
          </motion.div>
        ))}
      </div>
    </section>
  );
}

export function Footer() {
  return (
    <footer className="relative overflow-hidden border-t hairline">
      <div className="mx-auto max-w-6xl px-6 pb-10 pt-24">
        <p className="font-display text-[clamp(3rem,10vw,9rem)] leading-none tracking-[-0.03em] text-white/[0.06]">RetinAge</p>
        <div className="mt-10 flex flex-wrap items-end justify-between gap-6 text-[12px] text-dim">
          <p className="max-w-lg leading-relaxed">
            Research prototype. Not a diagnosis and not a medical device. Retinal images: BRSET (PhysioNet credentialed
            access) and ODIR-5K; no patient images or per-patient data are published on this site.
          </p>
          <p className="font-mono">RETFound · AutoMorph · BRSET · ODIR-5K</p>
        </div>
      </div>
    </footer>
  );
}
