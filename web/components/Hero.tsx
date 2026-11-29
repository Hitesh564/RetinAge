"use client";

import dynamic from "next/dynamic";
import { motion, useScroll, useTransform } from "motion/react";

const RetinaScene = dynamic(() => import("./three/RetinaScene"), { ssr: false });

const ease = [0.22, 1, 0.36, 1] as const;

function Line({ children, delay }: { children: React.ReactNode; delay: number }) {
  return (
    <span className="block overflow-hidden pb-[0.08em]">
      <motion.span
        className="block"
        initial={{ y: "110%" }}
        animate={{ y: 0 }}
        transition={{ duration: 1.1, delay, ease }}
      >
        {children}
      </motion.span>
    </span>
  );
}

export default function Hero({ images, patients }: { images: number | null; patients: number | null }) {
  const { scrollY } = useScroll();
  const fade = useTransform(scrollY, [0, 500], [1, 0]);
  const lift = useTransform(scrollY, [0, 500], [0, -80]);

  return (
    <section id="top" className="relative h-[100svh] min-h-[640px] w-full overflow-hidden">
      <RetinaScene />
      {/* readability gradient on the text side */}
      <div className="pointer-events-none absolute inset-0 bg-gradient-to-t from-void via-void/75 to-transparent md:bg-gradient-to-r md:from-void md:via-void/70 md:to-transparent" />
      <div className="pointer-events-none absolute inset-x-0 bottom-0 h-40 bg-gradient-to-t from-void to-transparent" />

      <motion.div style={{ opacity: fade, y: lift }} className="relative z-10 mx-auto flex h-full max-w-6xl flex-col justify-end px-6 pb-24 md:justify-center md:pb-0">
        <motion.p
          initial={{ opacity: 0, y: 10 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.8, delay: 0.2 }}
          className="mb-6 inline-flex w-fit items-center gap-2 rounded-full border hairline px-3 py-1 font-mono text-[11px] uppercase tracking-[0.18em] text-mute"
        >
          <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-ember" /> Research prototype
        </motion.p>
        <h1 className="max-w-3xl font-display text-[clamp(3.2rem,8vw,7.2rem)] leading-[0.92] tracking-[-0.02em]">
          <Line delay={0.35}>Your eyes</Line>
          <Line delay={0.5}>
            keep <em className="ember-gradient text-glow pr-2">time.</em>
          </Line>
        </h1>
        <motion.p
          initial={{ opacity: 0, y: 16 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 1, delay: 0.95, ease }}
          className="mt-7 max-w-md text-[17px] leading-relaxed text-mute"
        >
          RetinAge reads <span className="text-ink">biological age</span> from a single photograph of the retina, the
          only place you can see blood vessels without a scalpel, and shows which vessel changes go with an
          older-looking eye.
        </motion.p>
        <motion.div
          initial={{ opacity: 0, y: 16 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 1, delay: 1.15, ease }}
          className="mt-10 flex flex-wrap items-center gap-4"
        >
          <a href="#demo" className="group relative overflow-hidden rounded-full bg-gradient-to-r from-amber via-ember to-blood px-6 py-3 text-sm font-medium text-void shadow-[0_0_40px_-8px_#ff5a1f]">
            <span className="relative z-10">Try it on a retina</span>
            <span className="absolute inset-0 -translate-x-full bg-white/30 transition-transform duration-700 group-hover:translate-x-full" />
          </a>
          <a href="#pipeline" className="rounded-full border hairline px-6 py-3 text-sm text-ink/90 transition-colors hover:bg-white/5">
            See how it works
          </a>
        </motion.div>
        {images && patients && (
          <motion.p
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            transition={{ duration: 1, delay: 1.5 }}
            className="mt-14 font-mono text-[12px] text-dim"
          >
            Built on {images.toLocaleString()} retinal photographs from {patients.toLocaleString()} patients in Brazil and China.
          </motion.p>
        )}
      </motion.div>

      <motion.div
        initial={{ opacity: 0 }}
        animate={{ opacity: 1 }}
        transition={{ delay: 2 }}
        className="absolute bottom-8 left-1/2 z-10 hidden -translate-x-1/2 md:flex flex-col items-center gap-2 font-mono text-[10px] uppercase tracking-[0.3em] text-dim"
      >
        scroll
        <span className="h-10 w-px overflow-hidden bg-white/10">
          <motion.span className="block h-4 w-px bg-ember" animate={{ y: [-16, 40] }} transition={{ repeat: Infinity, duration: 1.6, ease: "easeInOut" }} />
        </span>
      </motion.div>
    </section>
  );
}
