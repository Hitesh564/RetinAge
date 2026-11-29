"use client";

import { motion, useScroll, useSpring, useMotionValueEvent } from "motion/react";
import { useState } from "react";

const links = [
  ["How it works", "#pipeline"],
  ["Results", "#results"],
  ["Explainability", "#explain"],
  ["Science", "#science"],
] as const;

export default function Nav() {
  const { scrollY, scrollYProgress } = useScroll();
  const progress = useSpring(scrollYProgress, { stiffness: 120, damping: 30 });
  const [solid, setSolid] = useState(false);
  useMotionValueEvent(scrollY, "change", (v) => setSolid(v > 40));

  return (
    <motion.header
      initial={{ y: -30, opacity: 0 }}
      animate={{ y: 0, opacity: 1 }}
      transition={{ duration: 0.9, delay: 0.4, ease: [0.22, 1, 0.36, 1] }}
      className="fixed inset-x-0 top-0 z-50"
    >
      <div className={`mx-auto mt-4 flex max-w-6xl items-center justify-between rounded-full px-5 py-3 transition-all duration-500 ${solid ? "glass" : "border border-transparent"}`}>
        <a href="#top" className="flex items-center gap-2.5">
          <span className="relative grid h-7 w-7 place-items-center">
            <span className="absolute inset-0 rounded-full bg-gradient-to-br from-amber to-blood opacity-90" />
            <span className="absolute inset-[5px] rounded-full bg-void" />
            <span className="absolute left-[7px] top-[11px] h-1.5 w-1.5 rounded-full bg-amber shadow-[0_0_8px_#ffb547]" />
          </span>
          <span className="text-[15px] font-medium tracking-tight">RetinAge</span>
        </a>
        <nav className="hidden items-center gap-7 text-[13px] text-mute md:flex">
          {links.map(([label, href]) => (
            <a key={href} href={href} className="transition-colors hover:text-ink">
              {label}
            </a>
          ))}
        </nav>
        <a
          href="#demo"
          className="rounded-full bg-ink px-4 py-1.5 text-[13px] font-medium text-void transition-transform hover:scale-[1.04]"
        >
          Try the demo
        </a>
      </div>
      <motion.div style={{ scaleX: progress }} className="fixed inset-x-0 top-0 h-[2px] origin-left bg-gradient-to-r from-amber via-ember to-blood" />
    </motion.header>
  );
}
