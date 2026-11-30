/* eslint-disable @next/next/no-img-element, @typescript-eslint/no-explicit-any */
"use client";

import { motion } from "motion/react";
import type { ReactNode } from "react";
import { INFO, type Job, type Step } from "./types";

const sign = (v: number | null | undefined, d = 1) => (v == null ? "–" : `${v > 0 ? "+" : ""}${v.toFixed(d)}`);

function Figure({ src, caption, pixelated }: { src?: string; caption: string; pixelated?: boolean }) {
  if (!src) return null;
  return (
    <figure className="min-w-0">
      <motion.div initial={{ opacity: 0, scale: 0.97, filter: "blur(8px)" }} animate={{ opacity: 1, scale: 1, filter: "blur(0px)" }}
        transition={{ duration: 0.7, ease: [0.22, 1, 0.36, 1] }} className="overflow-hidden rounded-2xl border hairline bg-black"> {/* prettier-ignore */}
        <img src={src} alt={caption} className="block w-full" style={pixelated ? { imageRendering: "pixelated" } : undefined} />
      </motion.div>
      <figcaption className="mt-2 font-mono text-[10px] uppercase tracking-[0.18em] text-dim">{caption}</figcaption>
    </figure>
  );
}

function Chip({ k, v, tone }: { k: string; v: ReactNode; tone?: "ember" | "ice" }) {
  return (
    <div className="rounded-2xl border hairline bg-white/[0.02] px-4 py-3">
      <p className="font-mono text-[10px] uppercase tracking-[0.18em] text-dim">{k}</p>
      <p className={`mt-1 font-display text-2xl ${tone === "ember" ? "text-ember" : tone === "ice" ? "text-ice" : ""}`}>{v}</p>
    </div>
  );
}

function Grid({ children, cols = 2 }: { children: ReactNode; cols?: number }) {
  return <div className={`grid gap-4 ${cols === 3 ? "sm:grid-cols-3" : cols === 1 ? "" : "sm:grid-cols-2"}`}>{children}</div>;
}

/** z-score bar on a -4 .. +4 axis with the ±2 "normal" band. */
function ZBar({ z }: { z: number | null }) {
  if (z == null) return <span className="font-mono text-[11px] text-dim">not measurable</span>;
  const x = (v: number) => `${((Math.max(-4, Math.min(4, v)) + 4) / 8) * 100}%`;
  return (
    <div className="relative h-2 rounded-full bg-white/5">
      <span className="absolute inset-y-0 rounded-full bg-white/[0.07]" style={{ left: x(-2), right: `calc(100% - ${x(2)})` }} />
      <span className="absolute top-[-4px] h-4 w-px bg-white/25" style={{ left: "50%" }} />
      <motion.span initial={{ left: "50%" }} animate={{ left: x(z) }} transition={{ duration: 1, ease: [0.22, 1, 0.36, 1] }}
        className={`absolute top-1/2 h-3 w-3 -translate-x-1/2 -translate-y-1/2 rounded-full ${Math.abs(z) > 2 ? "bg-ember shadow-[0_0_12px_#ff5a1f]" : "bg-ice"}`} /> {/* prettier-ignore */}
    </div>
  );
}

function Body({ step, job }: { step: Step; job: Job }) {
  const d = step.data;
  const im = step.images;
  switch (step.key) {
    case "input":
      return (
        <Grid>
          <Figure src={im.photo} caption="your photo" />
          <div className="space-y-3">
            {(d.checks ?? []).map((c: any) => (
              <div key={c.name} className="flex items-center justify-between gap-4 rounded-2xl border hairline px-4 py-3 text-[14px]">
                <span className="text-mute">{c.name}</span>
                <span className="flex items-center gap-2 text-right font-mono text-[12px]">
                  {c.value}
                  <span className={`h-2 w-2 rounded-full ${c.ok ? "bg-ice" : "bg-ember"}`} />
                </span>
              </div>
            ))}
            <p className={`pt-1 text-[14px] ${d.usable ? "text-ice" : "text-ember"}`}>
              {d.usable ? "Looks usable. Continuing." : "Some checks are weak; results may be unreliable. Continuing anyway."}
            </p>
          </div>
        </Grid>
      );
    case "preprocess":
      return (
        <Grid>
          <Figure src={im.input} caption={`${d.size} × ${d.size} px model input`} />
          <Figure src={im.patches} caption={`${d.patches} patches of ${d.patch} px`} />
        </Grid>
      );
    case "encode":
      return (
        <Grid>
          <Figure src={im.features} caption={`${d.dims} features (32 × 32)`} pixelated />
          <div className="grid content-start gap-3">
            <Chip k="feature size" v={`${d.dims} numbers`} />
            <Chip k="mirror averaging" v={d.flip_tta ? "on" : "off"} />
            <p className="text-[13px] leading-relaxed text-mute">{d.model}. Its weights are never changed: only the small ridge head on top was trained.</p>
          </div>
        </Grid>
      );
    case "estimate":
      return (
        <Grid>
          <Figure src={im.contributions} caption="weight × feature, in years" pixelated />
          <div className="grid content-start gap-3">
            <Chip k="raw predicted age" v={`${d.raw_age} y`} tone="ember" />
            <div className="rounded-2xl border hairline px-4 py-3 font-mono text-[12px] text-mute">
              {sign(d.sum_features)} y from the 1,024 features + {d.intercept} y constant = <span className="text-ink">{d.raw_age} y</span>
            </div>
            <div className="grid grid-cols-2 gap-3 font-mono text-[11px]">
              <div>
                <p className="mb-1 uppercase tracking-[0.16em] text-dim">push older</p>
                {(d.older ?? []).map((o: any) => <p key={o.dim} className="text-ember">#{o.dim} {sign(o.years, 2)}</p>)}
              </div>
              <div>
                <p className="mb-1 uppercase tracking-[0.16em] text-dim">pull younger</p>
                {(d.younger ?? []).map((o: any) => <p key={o.dim} className="text-ice">#{o.dim} {sign(o.years, 2)}</p>)}
              </div>
            </div>
          </div>
        </Grid>
      );
    case "correct":
      return <Correct d={d} />;
    case "automorph":
      return (
        <Grid>
          <Figure src={job.steps[0].images.photo} caption="your photo" />
          <Figure src={im.m0} caption="AutoMorph M0: cropped & standardised" />
        </Grid>
      );
    case "occlusion":
      return (
        <Grid>
          <Figure src={im.overlay} caption="orange = looks older · blue = looks younger" />
          <Figure src={im.heat} caption={`occlusion map, ${d.grid} grid, ±${d.max_years} y`} pixelated />
        </Grid>
      );
    case "vessels":
      return (
        <>
          <Grid>
            <Figure src={im.mask} caption="vessel mask" />
            <Figure src={im.overlay} caption="mask over the photo" />
          </Grid>
          <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-3"><Chip k="vessel pixels" v={`${d.vessel_pct}% of retina`} /></div>
        </>
      );
    case "artery_vein":
      return (
        <>
          <Grid>
            <Figure src={im.av} caption="arteries (orange) · veins (blue)" />
            <div className="grid content-start gap-3">
              <Chip k="artery pixels" v={`${d.artery_pct}%`} tone="ember" />
              <Chip k="vein pixels" v={`${d.vein_pct}%`} tone="ice" />
              <p className="text-[13px] leading-relaxed text-mute">Veins are usually wider and darker than arteries; the network learned this from expert-labelled images.</p>
            </div>
          </Grid>
        </>
      );
    case "disc":
      return (
        <Grid>
          <Figure src={im.disc} caption="optic disc (amber) · cup (blue)" />
          <div className="grid content-start gap-3">
            <Chip k="optic disc" v={d.found ? "found" : "not found"} tone={d.found ? "ice" : "ember"} />
            <p className="text-[13px] leading-relaxed text-mute">
              {d.found ? "Widths around the disc (zone B) can be measured." : "Without the disc, the zone-B widths (CRAE, CRVE, AVR) stay empty; the whole-image biomarkers still work. In the study the disc was found in 42% of photos."}
            </p>
          </div>
        </Grid>
      );
    case "biomarkers":
      return (
        <div className="space-y-2.5">
          <div className="grid grid-cols-[minmax(120px,190px)_1fr_56px] gap-3 font-mono text-[10px] uppercase tracking-[0.16em] text-dim">
            <span>biomarker</span><span className="flex justify-between"><span>-4</span><span>healthy ±2</span><span>+4</span></span><span className="text-right">z</span>
          </div>
          {(d.rows ?? []).map((r: any) => (
            <div key={r.biomarker} className="grid grid-cols-[minmax(120px,190px)_1fr_56px] items-center gap-3 text-[13px]">
              <span className={r.core ? "text-mute" : "text-dim"}>{r.label}{!r.core && " *"}</span>
              <ZBar z={r.z} />
              <span className={`text-right font-mono ${r.flag ? "text-ember" : ""}`}>{r.z == null ? "–" : sign(r.z, 2)}</span>
            </div>
          ))}
          <p className="pt-2 font-mono text-[11px] text-dim">* needs the optic disc (extended set, not in the core model) · reference: {d.camera}</p>
        </div>
      );
    case "explain":
      return <ExplainView d={d} im={im} />;
    case "report":
      return <Report job={job} />;
  }
  return null;
}

function Correct({ d }: { d: any }) {
  const lo = d.normal_range?.[0] ?? -8, hi = d.normal_range?.[1] ?? 8;
  const span = Math.max(15, Math.abs(d.corrected_gap ?? 0) + 3, Math.abs(d.raw_gap ?? 0) + 3);
  const x = (v: number) => `${((v + span) / (2 * span)) * 100}%`;
  return (
    <div className="space-y-6">
      <div className="grid gap-3 sm:grid-cols-4">
        <Chip k="raw age − your age" v={`${sign(d.raw_gap)} y`} />
        <Chip k={`expected drift at ${d.age}`} v={`${sign(d.expected_bias)} y`} />
        <Chip k="corrected gap" v={`${sign(d.corrected_gap)} y`} tone={d.outside ? "ember" : "ice"} />
        <Chip k="retinal age" v={`${d.retinal_age} y`} tone="ember" />
      </div>
      <div>
        <div className="relative h-14">
          <div className="absolute inset-x-0 top-1/2 h-px bg-white/15" />
          <div className="absolute top-1/2 h-6 -translate-y-1/2 rounded-full bg-ice/10 ring-1 ring-ice/30" style={{ left: x(lo), right: `calc(100% - ${x(hi)})` }} />
          <span className="absolute top-1/2 h-8 w-px -translate-y-1/2 bg-white/40" style={{ left: x(0) }} />
          <motion.span initial={{ left: x(d.raw_gap ?? 0) }} animate={{ left: x(d.corrected_gap ?? 0) }} transition={{ delay: 0.5, duration: 1.4, ease: [0.22, 1, 0.36, 1] }}
            className={`absolute top-1/2 h-4 w-4 -translate-x-1/2 -translate-y-1/2 rounded-full ${d.outside ? "bg-ember shadow-[0_0_18px_#ff5a1f]" : "bg-ice shadow-[0_0_18px_#6fe3ff]"}`} /> {/* prettier-ignore */}
        </div>
        <div className="flex justify-between font-mono text-[10px] text-dim">
          <span>{-span} y</span><span>healthy range {sign(lo)} to {sign(hi)} y</span><span>+{span} y</span>
        </div>
      </div>
      <p className="font-mono text-[12px] text-mute">
        gap = (raw − age) − ({d.slope} × age {d.intercept >= 0 ? "+" : "−"} {Math.abs(d.intercept)}) = {sign(d.raw_gap)} − ({sign(d.expected_bias)}) = <span className="text-ink">{sign(d.corrected_gap)} y</span>
      </p>
    </div>
  );
}

const REGION: Record<string, string> = { vessel: "All vessels", artery: "Arteries", vein: "Veins", disc: "Optic disc", background: "Background" };

function ExplainView({ d, im }: { d: any; im: Record<string, string> }) {
  const rows: any[] = d.contributions ?? [];
  const max = Math.max(0.5, ...rows.map((r) => Math.abs(r.years)));
  return (
    <Grid>
      <div className="space-y-5">
        <Figure src={im.overlay} caption="age-raising regions (orange) + vessel outline (blue)" />
        <div className="flex flex-wrap gap-2">
          {(d.regions ?? []).filter((r: any) => r.enrichment != null).map((r: any) => (
            <span key={r.region} className="rounded-full border hairline px-3 py-1 font-mono text-[11px] text-mute">
              {REGION[r.region]} <span className={r.enrichment > 1 ? "text-ember" : "text-ice"}>×{r.enrichment.toFixed(2)}</span>
            </span>
          ))}
        </div>
        <p className="text-[12px] text-dim">× = share of the age-raising signal in that region ÷ the region&apos;s share of the retina (×1 = no preference).</p>
      </div>
      <div>
        <p className="mb-4 font-mono text-[10px] uppercase tracking-[0.16em] text-dim">years of gap associated with each biomarker</p>
        <div className="space-y-2.5">
          {rows.map((r) => (
            <div key={r.label} className="grid grid-cols-[minmax(110px,150px)_1fr_52px] items-center gap-3 text-[13px]">
              <span className="text-mute">{r.label}</span>
              <div className="relative h-2 rounded-full bg-white/5">
                <span className="absolute left-1/2 top-[-4px] h-4 w-px bg-white/20" />
                <motion.span initial={{ width: 0 }} animate={{ width: `${(Math.abs(r.years) / max) * 50}%` }} transition={{ duration: 1 }}
                  style={r.years < 0 ? { right: "50%" } : { left: "50%" }}
                  className={`absolute top-0 h-full rounded-full ${r.years < 0 ? "bg-ice" : "bg-ember"} ${r.significant ? "" : "opacity-40"}`} /> {/* prettier-ignore */}
              </div>
              <span className="text-right font-mono">{sign(r.years, 2)}</span>
            </div>
          ))}
        </div>
        <p className="pt-4 font-mono text-[11px] text-dim">z × coefficient (years per SD) · faded = not significant in the study · associations, not causes</p>
      </div>
    </Grid>
  );
}

export function Report({ job }: { job: Job }) {
  const get = (k: string) => job.steps.find((s) => s.key === k);
  const c = get("correct")?.data ?? {};
  const bio = get("biomarkers");
  const ex = get("explain");
  const flags = (bio?.data.rows ?? []).filter((r: any) => r.flag);
  const top = (ex?.data.contributions ?? []).slice(0, 3);
  return (
    <div className="grid gap-6 md:grid-cols-[1fr_1.2fr]">
      <div className="space-y-4">
        <div className="grid grid-cols-2 gap-3">
          <Figure src={get("input")?.images.photo} caption="photo" />
          <Figure src={ex?.images.overlay ?? get("vessels")?.images.overlay} caption={ex ? "where the model looks" : "vessels"} />
        </div>
        <div className="rounded-2xl border hairline p-5">
          <p className="font-mono text-[10px] uppercase tracking-[0.18em] text-dim">retinal age</p>
          <p className="mt-1 font-display text-6xl">{c.retinal_age}<span className="ml-2 text-xl text-mute">years</span></p>
          <p className={`mt-2 ${c.outside ? "text-ember" : "text-ice"}`}>
            Gap {sign(c.corrected_gap)} y · {c.outside ? "outside" : "within"} the healthy range ({sign(c.normal_range?.[0])} to {sign(c.normal_range?.[1])} y)
          </p>
          <p className="mt-1 text-[13px] text-dim">chronological age {c.age} · raw model output {c.raw_age}</p>
        </div>
      </div>
      <div className="space-y-4 text-[14px]">
        <div className="rounded-2xl border hairline p-5">
          <p className="mb-3 font-mono text-[10px] uppercase tracking-[0.18em] text-dim">biomarkers outside the healthy range (|z| &gt; 2)</p>
          {bio?.status !== "done" ? <p className="text-dim">Vessel analysis {bio?.status === "skipped" ? "not available" : "not finished"}.</p>
            : flags.length ? flags.map((r: any) => <p key={r.biomarker} className="text-mute">{r.label} <span className="font-mono text-ember">z {sign(r.z, 1)}</span></p>)
            : <p className="text-ice">None: every measured vessel biomarker is within the healthy range.</p>} {/* prettier-ignore */}
        </div>
        <div className="rounded-2xl border hairline p-5">
          <p className="mb-3 font-mono text-[10px] uppercase tracking-[0.18em] text-dim">top associations with this eye&apos;s gap</p>
          {top.length ? top.map((r: any) => (
            <p key={r.label} className="text-mute">{r.label}: <span className={`font-mono ${r.years > 0 ? "text-ember" : "text-ice"}`}>{sign(r.years, 2)} y</span> <span className="text-dim">(z {sign(r.z, 1)})</span></p>
          )) : <p className="text-dim">Needs the vessel analysis.</p>}
        </div>
        <div className="rounded-2xl border hairline p-5 font-mono text-[11px] text-dim">
          <p>{job.steps.filter((s) => s.status === "done").length} of {job.steps.length} steps · {job.elapsed.toFixed(0)} s on this machine</p>
          <p className="mt-2 text-mute">{job.disclaimer}</p>
        </div>
      </div>
    </div>
  );
}

export default function StepView({ step, job, index }: { step: Step; job: Job; index: number }) {
  const info = INFO[step.key];
  return (
    <div>
      <div className="mb-6 flex flex-wrap items-baseline justify-between gap-3">
        <div>
          <p className="font-mono text-[11px] uppercase tracking-[0.25em] text-ember">{String(index + 1).padStart(2, "0")} · {info?.act}</p>
          <h3 className="mt-2 font-display text-[clamp(1.8rem,3vw,2.6rem)] leading-tight">{step.title}</h3>
        </div>
        {step.seconds != null && <span className="font-mono text-[11px] text-dim">{step.seconds.toFixed(1)} s</span>}
      </div>
      <p className="mb-8 max-w-3xl text-[15px] leading-relaxed text-mute">{info?.body}</p>
      {step.status === "done" ? (
        <Body step={step} job={job} />
      ) : step.status === "running" ? (
        <Running step={step} job={job} />
      ) : step.status === "pending" ? (
        <p className="font-mono text-[12px] text-dim">Waiting for the previous steps…</p>
      ) : (
        <p className="rounded-2xl border border-ember/30 px-4 py-3 text-[14px] text-ember">
          {step.status === "skipped" ? "Skipped: " : "Failed: "}{step.data.reason ?? "unknown reason"}
        </p>
      )}
    </div>
  );
}

function Running({ step, job }: { step: Step; job: Job }) {
  const base = job.steps.find((s) => s.key === "automorph")?.images.m0 ?? job.steps[0]?.images.photo;
  return (
    <div className="relative mx-auto max-w-md overflow-hidden rounded-2xl border hairline bg-black">
      {base && <img src={base} alt="" className="block w-full opacity-40 blur-[1px]" />}
      <motion.div className="absolute inset-x-0 h-24 bg-gradient-to-b from-transparent via-ember/35 to-transparent"
        initial={{ top: "-25%" }} animate={{ top: "105%" }} transition={{ duration: 2.2, repeat: Infinity, ease: "linear" }} /> {/* prettier-ignore */}
      <div className="absolute inset-0 grid place-items-center">
        <span className="rounded-full border hairline bg-void/70 px-4 py-2 font-mono text-[12px] text-ink backdrop-blur">
          running · typically ~{INFO[step.key]?.eta ?? 10} s
        </span>
      </div>
    </div>
  );
}
