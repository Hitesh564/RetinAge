"use client";

import { AnimatePresence, motion } from "motion/react";
import { useCallback, useEffect, useRef, useState } from "react";
import StepView from "./demo/StepView";
import { INFO, totalEta, type Job } from "./demo/types";

/** API base: NEXT_PUBLIC_API_URL, or the local API when the site itself runs on this machine. */
function useApi() {
  const [api, setApi] = useState<string | null>(null);
  useEffect(() => {
    const env = process.env.NEXT_PUBLIC_API_URL;
    const local = ["localhost", "127.0.0.1"].includes(window.location.hostname) ? "http://127.0.0.1:8000" : null;
    // eslint-disable-next-line react-hooks/set-state-in-effect
    setApi((env || local || "").replace(/\/$/, "") || null);
  }, []);
  return api;
}

type Health = { model_loaded: boolean; analysis: boolean; automorph: boolean } | null;

export default function Demo() {
  const api = useApi();
  const [health, setHealth] = useState<Health | "offline">(null);
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [age, setAge] = useState(55);
  const [sex, setSex] = useState<"F" | "M">("F");
  const [camera, setCamera] = useState("canon");
  const [job, setJob] = useState<Job | null>(null);
  const [error, setError] = useState("");
  const [sending, setSending] = useState(false);
  const [picked, setPicked] = useState<number | null>(null);
  const [jobId, setJobId] = useState<string | null>(null);
  const panel = useRef<HTMLDivElement>(null);

  // health check; retries every 4 s while the model server is starting or offline
  useEffect(() => {
    if (!api) return;
    let stop = false;
    let t: ReturnType<typeof setTimeout>;
    const check = () =>
      fetch(`${api}/health`)
        .then((r) => r.json())
        .then((h) => !stop && setHealth(h))
        .catch(() => {
          if (stop) return;
          setHealth("offline");
          t = setTimeout(check, 4000);
        });
    check();
    return () => { stop = true; clearTimeout(t); }; // prettier-ignore
  }, [api]);

  const pick = useCallback((f: File | undefined) => {
    if (!f) return;
    setFile(f);
    setPreview(URL.createObjectURL(f));
    setJob(null);
    setJobId(null);
    setError("");
  }, []);

  // poll the job until it finishes (cancelled when a new job starts or the page unmounts)
  useEffect(() => {
    if (!api || !jobId) return;
    let stop = false;
    let t: ReturnType<typeof setTimeout>;
    const tick = () =>
      fetch(`${api}/analyze/${jobId}`)
        .then(async (r) => (r.ok ? r.json() : Promise.reject(new Error(await r.text()))))
        .then((j: Job) => {
          if (stop) return;
          setJob(j);
          if (j.status === "queued" || j.status === "running") t = setTimeout(tick, 1200);
        })
        .catch((e) => !stop && setError(e instanceof Error ? e.message : "lost the connection to the model"));
    t = setTimeout(tick, 800);
    return () => { stop = true; clearTimeout(t); }; // prettier-ignore
  }, [api, jobId]);

  async function run() {
    if (!file || !api) return;
    setSending(true);
    setError("");
    setPicked(null);
    try {
      const body = new FormData();
      body.append("file", file);
      body.append("age", String(age));
      body.append("sex", sex);
      body.append("camera", camera);
      const res = await fetch(`${api}/analyze`, { method: "POST", body });
      if (!res.ok) {
        const t = await res.text();
        throw new Error((() => { try { return JSON.parse(t).detail; } catch { return t; } })()); // prettier-ignore
      }
      const j: Job = await res.json();
      setJob(j);
      setJobId(j.id);
      setTimeout(() => panel.current?.scrollIntoView({ behavior: "smooth", block: "start" }), 300);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Request failed");
    } finally {
      setSending(false);
    }
  }

  // the step on screen: the one the user clicked, else the latest finished / running one
  const live = job ? Math.max(0, job.steps.findLastIndex((s) => s.status !== "pending" && s.status !== "skipped")) : 0;
  const shown = picked ?? live;
  const doneEta = job ? job.steps.filter((s) => s.status === "done" || s.status === "skipped").reduce((a, s) => a + (INFO[s.key]?.eta ?? 0), 0) : 0;
  const progress = job ? (job.status === "done" ? 1 : Math.min(0.98, doneEta / totalEta)) : 0;
  const busy = sending || job?.status === "running" || job?.status === "queued";
  const online = health && health !== "offline" && health.analysis;

  return (
    <section id="demo" className="relative mx-auto max-w-6xl px-6 py-36">
      <div className="pointer-events-none absolute right-0 top-20 h-[420px] w-[420px] rounded-full bg-ember/10 blur-[140px]" />
      <p className="mb-6 font-mono text-[11px] uppercase tracking-[0.3em] text-ember">Live demo · the whole pipeline</p>
      <div className="grid items-end gap-8 md:grid-cols-[1.4fr_1fr]">
        <h2 className="max-w-3xl font-display text-[clamp(2.4rem,5vw,4.4rem)] leading-[1.02]">
          Drop in a retina. <em className="ember-gradient">Watch every step.</em>
        </h2>
        <p className="text-mute">
          The real pipeline runs on your photo: RETFound and the bias correction in seconds, then AutoMorph segments
          the vessels, measures them and explains the result. Each step appears here the moment it finishes.
        </p>
      </div>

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
              <p className="mt-1 text-[13px] text-dim">JPG or PNG · deleted when the analysis ends</p>
            </div>
          )}
        </label>

        <div className="glass flex flex-col rounded-3xl p-8">
          <label className="font-mono text-[11px] uppercase tracking-[0.22em] text-mute" htmlFor="age">Chronological age</label>
          <div className="mt-3 flex items-center gap-4">
            <input id="age" type="range" min={18} max={90} value={age} onChange={(e) => setAge(+e.target.value)} className="w-full accent-[#ff5a1f]" />
            <span className="w-16 text-right font-display text-4xl">{age}</span>
          </div>

          <div className="mt-6 grid grid-cols-2 gap-4">
            <div>
              <p className="font-mono text-[11px] uppercase tracking-[0.22em] text-mute">Sex</p>
              <div className="mt-2 flex rounded-full border hairline p-1">
                {(["F", "M"] as const).map((s) => (
                  <button key={s} onClick={() => setSex(s)} className={`flex-1 rounded-full py-1.5 text-[13px] transition-colors ${sex === s ? "bg-white/10 text-ink" : "text-dim"}`}>
                    {s === "F" ? "Female" : "Male"}
                  </button>
                ))}
              </div>
            </div>
            <div>
              <label htmlFor="cam" className="font-mono text-[11px] uppercase tracking-[0.22em] text-mute">Camera</label>
              <select id="cam" value={camera} onChange={(e) => setCamera(e.target.value)}
                className="mt-2 w-full rounded-full border hairline bg-void px-3 py-2 text-[13px] text-ink"> {/* prettier-ignore */}
                <option value="canon">Canon CR</option>
                <option value="nikon">Nikon NF5050</option>
                <option value="other">Other / unknown</option>
              </select>
            </div>
          </div>
          <p className="mt-2 text-[11px] text-dim">Sex and camera only choose the healthy reference for the vessel z-scores.</p>

          <button onClick={run} disabled={!file || !online || busy}
            className="mt-7 rounded-full bg-gradient-to-r from-amber via-ember to-blood px-6 py-3 text-sm font-medium text-void transition-opacity disabled:cursor-not-allowed disabled:opacity-40"> {/* prettier-ignore */}
            {sending ? "Uploading…" : busy ? "Pipeline running…" : "Run the full pipeline"}
          </button>
          <p className="mt-3 flex items-center gap-2 font-mono text-[11px] text-dim">
            <span className={`h-1.5 w-1.5 rounded-full ${online ? "bg-ice" : health === "offline" ? "bg-blood" : "bg-amber animate-pulse"}`} />
            {!api ? "model server not configured for this site"
              : health === null ? "connecting to the model…"
              : health === "offline" ? "model server offline · start it with: uvicorn api.app:app --port 8000"
              : `model online${health.automorph ? " · AutoMorph ready" : " · AutoMorph not installed (age only)"}`} {/* prettier-ignore */}
          </p>
          {error && <p className="mt-3 text-[13px] text-blood">{error}</p>}
          <p className="mt-auto pt-6 text-[12px] leading-relaxed text-dim">
            Research prototype, not a diagnosis. Only upload images you have the right to share.
          </p>
        </div>
      </div>

      <AnimatePresence>
        {job && (
          <motion.div ref={panel} initial={{ opacity: 0, y: 40 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }}
            transition={{ duration: 0.8, ease: [0.22, 1, 0.36, 1] }} className="mt-10 scroll-mt-24"> {/* prettier-ignore */}
            <div className="glass overflow-hidden rounded-3xl">
              <div className="flex flex-wrap items-center justify-between gap-3 border-b hairline px-6 py-4 font-mono text-[11px] text-mute">
                <span className="flex items-center gap-2">
                  <span className={`h-1.5 w-1.5 rounded-full ${job.status === "done" ? "bg-ice" : job.status === "error" ? "bg-blood" : "animate-pulse bg-ember"}`} />
                  {job.status === "queued" ? `waiting in line (${job.queue_position} ahead)` : job.status === "done" ? "pipeline finished" : job.status === "error" ? "stopped" : "pipeline running"}
                  {" · "}{job.elapsed.toFixed(0)} s
                </span>
                {job.error && <span className="text-ember">{job.error.slice(0, 120)}</span>}
              </div>
              <div className="h-[2px] bg-white/5">
                <motion.div className="h-full bg-gradient-to-r from-amber via-ember to-blood" animate={{ width: `${progress * 100}%` }} transition={{ duration: 0.8 }} />
              </div>

              <div className="grid md:grid-cols-[250px_1fr]">
                <ol className="flex gap-1 overflow-x-auto border-b hairline p-3 md:block md:space-y-1 md:border-b-0 md:border-r">
                  {job.steps.map((s, i) => {
                    const active = i === shown;
                    return (
                      <li key={s.key} className="shrink-0">
                        <button onClick={() => setPicked(i === live && picked === null ? null : i)} disabled={s.status === "pending"}
                          className={`flex w-full items-center gap-3 rounded-xl px-3 py-2 text-left text-[13px] transition-colors ${active ? "bg-white/[0.07] text-ink" : "text-mute hover:bg-white/[0.03]"} disabled:cursor-default disabled:opacity-40`}> {/* prettier-ignore */}
                          <Dot status={s.status} />
                          <span className="hidden font-mono text-[10px] text-dim md:inline">{String(i + 1).padStart(2, "0")}</span>
                          <span className="whitespace-nowrap md:whitespace-normal">{s.title}</span>
                        </button>
                        {i === 4 && <p className="hidden px-3 pb-1 pt-3 font-mono text-[9px] uppercase tracking-[0.2em] text-dim md:block">Branch B · AutoMorph</p>}
                      </li>
                    );
                  })}
                  {picked !== null && (
                    <li className="shrink-0 md:pt-2">
                      <button onClick={() => setPicked(null)} className="px-3 py-2 font-mono text-[11px] text-ember">follow live →</button>
                    </li>
                  )}
                </ol>
                <div className="min-h-[520px] p-6 md:p-10">
                  <AnimatePresence mode="wait">
                    <motion.div key={`${shown}-${job.steps[shown]?.status}`} initial={{ opacity: 0, x: 24 }} animate={{ opacity: 1, x: 0 }} exit={{ opacity: 0, x: -24 }}
                      transition={{ duration: 0.45, ease: [0.22, 1, 0.36, 1] }}> {/* prettier-ignore */}
                      <StepView step={job.steps[shown]} job={job} index={shown} />
                    </motion.div>
                  </AnimatePresence>
                </div>
              </div>
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </section>
  );
}

function Dot({ status }: { status: string }) {
  if (status === "running") return <span className="relative h-2.5 w-2.5 shrink-0"><span className="absolute inset-0 animate-ping rounded-full bg-ember/70" /><span className="absolute inset-0 rounded-full bg-ember" /></span>;
  const c = status === "done" ? "bg-ice" : status === "error" ? "bg-blood" : status === "skipped" ? "bg-white/20" : "border border-white/20";
  return <span className={`h-2.5 w-2.5 shrink-0 rounded-full ${c}`} />;
}
