"use client";

import dynamic from "next/dynamic";

const Experience = dynamic(() => import("./three/Experience"), { ssr: false });

/** The fixed 3-D film plus a readability veil on the text side. */
export default function Stage() {
  return (
    <>
      <Experience />
      <div aria-hidden className="pointer-events-none fixed inset-0 z-[1] bg-gradient-to-t from-void/90 via-void/30 to-transparent md:bg-gradient-to-r md:from-void/80 md:via-void/25 md:to-transparent" />
    </>
  );
}
