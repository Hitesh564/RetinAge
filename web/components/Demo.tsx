"use client";

import { AnimatePresence, motion } from "motion/react";
import { useCallback, useState } from "react";

const API = process.env.NEXT_PUBLIC_API_URL;

type Result = { retinal_age: number; corrected_gap: number; normal_range: [number, number]; outside_normal_range: boolean };

export default function Demo() {
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [age, setAge] = useState(50);
  const [state, setState] = useState<"idle" | "loading" | "done" | "error">("idle");
  const [result, setResult] = useState<Result | null>(null);
  const [error, setError] = useState("");

  const pick = useCallback((f: File | undefined) => {
    if (!f) return;
    setFile(f);
    setPreview(URL.createObjectURL(f));
    setState("idle");
    setResult(null);
  }, []);

  async function run() {
    if (!file || !API) return;
    setState("loading");
    try {
      const body = new FormData();
      body.append("file", file);
      body.append("age", String(age));
      const res = await fetch(`${API.replace(/\/$/, "")}/predict`, { method: "POST", body });
      if (!res.ok) throw new Error(await res.text());
      setResult(await res.json());
      setState("done");
    } catch (e) {
      setError(e instanceof Error ? e.message : "Request failed");
      setState("error");
    }
  }

  return (
    <section id="demo" className="relative mx-auto max-w-6xl px-6 py-36">
      <div className="pointer-events-none absolute right-0 top-20 h-[420px] w-[420px] rounded-full bg-ember/10 blur-[140px]" />
      <p className="mb-6 font-mono text-[11px] uppercase tracking-[0.3em] text-ember">Live demo</p>
      <h2 className="max-w-3xl font-display text-[clamp(2.4rem,5vw,4.4rem)] leading-[1.02]">
        Drop in a retina. <em className="ember-gradient">Get its age.</em>
      </h2>

      <div className="mt-14 grid gap-5 md:grid-cols-[1.1fr_1fr]">
        <label
          onDragOver={(e) => e.preventDefault()}
          onDrop={(e) => { e.preventDefault(); pick(e.dataTransfer.files?.[0]); }} // prettier-ignore
          className="glass group relative flex aspect-[4/3] cursor-pointer items-center justify-center overflow-hidden rounded-3xl border-dashed"
        >
          <input type="file" accept="image/jpeg,image/png" className="hidden" onChange={(e) => pick(e.target.files?.[0])} />
          {preview ? (
            // eslint-disable-next-line @next/next/no-img-element
            <img src={preview} alt="Selected fundus photograph" className="h-full w-full object-contain p-4" />
          ) : (
            <div className="text-center">
              <div className="mx-auto mb-5 grid h-16 w-16 place-items-center rounded-full border hairline transition-transform duration-500 group-hover:scale-110">
                <span className="h-3 w-3 rounded-full bg-ember shadow-[0_0_20px_#ff5a1f]" />
              </div>
              <p className="text-ink">Drop a colour fundus photo</p>
              <p className="mt-1 text-[13px] text-dim">JPG or PNG · processed in memory, never stored</p>
            </div>
          )}
        </label>

        <div className="glass flex flex-col rounded-3xl p-8">
          <label className="font-mono text-[11px] uppercase tracking-[0.22em] text-mute" htmlFor="age">
            Chronological age
          </label>
          <div className="mt-4 flex items-center gap-4">
            <input id="age" type="range" min={18} max={90} value={age} onChange={(e) => setAge(+e.target.value)} className="w-full accent-[#ff5a1f]" />
            <span className="w-16 text-right font-display text-4xl">{age}</span>
          </div>

          <button
            onClick={run}
            disabled={!file || !API || state === "loading"}
            className="mt-8 rounded-full bg-gradient-to-r from-amber via-ember to-blood px-6 py-3 text-sm font-medium text-void transition-opacity disabled:cursor-not-allowed disabled:opacity-40"
          >
            {state === "loading" ? "Reading the retina..." : "Estimate retinal age"}
          </button>
          {!API && (
            <p className="mt-4 text-[13px] text-dim">
              The live model is being deployed. Until then, the demo runs on the research machine only.
            </p>
          )}

          <AnimatePresence mode="wait">
            {state === "done" && result && (
              <motion.div key="r" initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }} className="mt-8 border-t hairline pt-6">
                <p className="font-mono text-[11px] uppercase tracking-[0.22em] text-mute">Retinal age</p>
                <p className="mt-2 font-display text-6xl">{result.retinal_age.toFixed(1)}<span className="ml-2 text-2xl text-mute">years</span></p>
                <p className={`mt-3 text-[15px] ${result.outside_normal_range ? "text-ember" : "text-ice"}`}>
                  Gap {result.corrected_gap > 0 ? "+" : ""}{result.corrected_gap.toFixed(1)} years · {result.outside_normal_range ? "outside" : "within"} the healthy range
                  ({result.normal_range[0].toFixed(1)} to +{result.normal_range[1].toFixed(1)})
                </p>
              </motion.div>
            )}
            {state === "error" && (
              <motion.p key="e" initial={{ opacity: 0 }} animate={{ opacity: 1 }} className="mt-6 text-[13px] text-blood">
                {error}
              </motion.p>
            )}
          </AnimatePresence>
          <p className="mt-auto pt-8 text-[12px] leading-relaxed text-dim">
            Research prototype, not a diagnosis. Do not upload images you do not have the right to share.
          </p>
        </div>
      </div>
    </section>
  );
}
