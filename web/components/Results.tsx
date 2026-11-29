"use client";

import { animate, motion, useInView } from "motion/react";
import { useEffect, useRef, useState } from "react";
import type { SiteData } from "@/lib/data";
import Tilt from "./Tilt";

function CountUp({ value, decimals = 0 }: { value: number; decimals?: number }) {
  const ref = useRef<HTMLSpanElement>(null);
  const inView = useInView(ref, { once: true, margin: "-80px" });
  const [v, setV] = useState(0);
  useEffect(() => {
    if (!inView) return;
    const c = animate(0, value, { duration: 1.8, ease: [0.22, 1, 0.36, 1], onUpdate: setV });
    return () => c.stop();
  }, [inView, value]);
  return <span ref={ref}>{v.toLocaleString(undefined, { minimumFractionDigits: decimals, maximumFractionDigits: decimals })}</span>;
}

function Pending({ what }: { what: string }) {
  return (
    <span className="inline-flex items-center gap-2 font-mono text-[12px] text-dim">
      <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-amber" /> {what}
    </span>
  );
}

function Stat({ label, value, unit, decimals = 0, sub, pending }: {
  label: string; value: number | null | undefined; unit?: string; decimals?: number; sub?: string; pending?: string;
}) {
  return (
    <Tilt className="rounded-3xl">
    <motion.div
      initial={{ opacity: 0, y: 30 }}
      whileInView={{ opacity: 1, y: 0 }}
      viewport={{ once: true, margin: "-60px" }}
      transition={{ duration: 0.9, ease: [0.22, 1, 0.36, 1] }}
      className="glass group relative overflow-hidden rounded-3xl p-7"
    >
      <div className="pointer-events-none absolute -right-16 -top-16 h-40 w-40 rounded-full bg-ember/10 blur-3xl transition-opacity duration-700 group-hover:opacity-100" />
      <p className="font-mono text-[11px] uppercase tracking-[0.22em] text-mute">{label}</p>
      <p className="mt-5 font-display text-6xl leading-none">
        {value == null ? <Pending what={pending ?? "computing"} /> : (<><CountUp value={value} decimals={decimals} />{unit && <span className="ml-1 text-2xl text-mute">{unit}</span>}</>)}
      </p>
      {sub && <p className="mt-4 text-[13px] leading-relaxed text-dim">{sub}</p>}
    </motion.div>
    </Tilt>
  );
}

function GroupChart({ groups }: { groups: NonNullable<SiteData["groups"]> }) {
  const rows = groups.filter((g) => g.adj_diff != null || g.group.startsWith("Healthy"));
  const max = Math.max(1, ...rows.flatMap((g) => [Math.abs(g.adj_ci?.[0] ?? 0), Math.abs(g.adj_ci?.[1] ?? 0)]));
  const x = (v: number) => 50 + (v / max) * 45;
  return (
    <div className="space-y-3">
      {rows.map((g, i) => {
        const healthy = g.group.startsWith("Healthy");
        const d = healthy ? 0 : g.adj_diff!;
        return (
          <motion.div key={g.group} initial={{ opacity: 0, x: -20 }} whileInView={{ opacity: 1, x: 0 }} viewport={{ once: true }}
            transition={{ delay: i * 0.06, duration: 0.6 }} className="grid grid-cols-[170px_1fr_70px] items-center gap-4 text-[13px]"> {/* prettier-ignore */}
            <span className={healthy ? "text-ink" : "text-mute"}>{g.group.replace(" (reference)", "")}</span>
            <div className="relative h-6">
              <span className="absolute left-1/2 top-0 h-full w-px bg-white/15" />
              {!healthy && g.adj_ci && g.adj_ci[0] != null && (
                <span className="absolute top-1/2 h-px -translate-y-1/2 bg-white/30" style={{ left: `${x(g.adj_ci[0])}%`, width: `${x(g.adj_ci[1]!) - x(g.adj_ci[0])}%` }} />
              )}
              <motion.span initial={{ scale: 0 }} whileInView={{ scale: 1 }} viewport={{ once: true }} transition={{ delay: 0.3 + i * 0.06 }}
                className={`absolute top-1/2 h-3 w-3 -translate-x-1/2 -translate-y-1/2 rounded-full ${healthy ? "bg-ink" : d > 0 ? "bg-ember shadow-[0_0_12px_#ff5a1f]" : "bg-ice"}`}
                style={{ left: `${x(d)}%` }} /> {/* prettier-ignore */}
            </div>
            <span className="text-right font-mono text-ink">{healthy ? "ref" : `${d > 0 ? "+" : ""}${d.toFixed(1)} y`}</span>
          </motion.div>
        );
      })}
      <p className="pt-2 font-mono text-[11px] text-dim">
        Difference in bias-corrected gap vs healthy test eyes, adjusted for age, sex and dataset (95% CI, patient-clustered).
      </p>
    </div>
  );
}

export default function Results({ data }: { data: SiteData }) {
  const am = data.age_model;
  const b = data.bias;
  const total = data.dataset?.total;
  return (
    <section id="results" data-act="Results" className="relative mx-auto max-w-6xl px-6 py-36">
      <p className="mb-6 font-mono text-[11px] uppercase tracking-[0.3em] text-ember">Results</p>
      <h2 className="max-w-3xl font-display text-[clamp(2.4rem,5vw,4.4rem)] leading-[1.02]">
        Measured on eyes the model <em className="ember-gradient">never saw.</em>
      </h2>
      <p className="mt-6 max-w-xl text-mute">
        Every number below is produced by the pipeline on held-out data and exported automatically. Values still being
        computed are marked as such: nothing here is a placeholder.
      </p>

      <div className="mt-16 grid gap-5 md:grid-cols-3">
        <Stat label="Retinal photographs" value={total?.images} sub={`${total?.patients?.toLocaleString() ?? "?"} patients · BRSET (Brazil) + ODIR-5K (China)`} />
        <Stat label="Healthy reference" value={total?.healthy_patients} unit="patients" sub="Only these teach the model what normal aging looks like" />
        <Stat label="Mean absolute error" value={am?.test_mae} unit="years" decimals={2} sub={am ? `Healthy test set, n = ${am.test_n} images · R² ${am.test_r2}` : "Healthy test set (held out by patient)"} pending="computing on the laptop" />
      </div>
      <div className="mt-5 grid gap-5 md:grid-cols-2">
        <Stat label="Age bias before correction" value={b?.r_before} decimals={3} sub="Correlation of the raw gap with age on healthy test eyes" pending="after the age model" />
        <Stat label="Age bias after correction" value={b?.r_after} decimals={3} sub={b ? `Normal range ±${b.normal_range[1]} years (1.96 SD)` : "Target: |r| < 0.05"} pending="after the age model" />
      </div>

      <motion.div initial={{ opacity: 0, y: 30 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ once: true }} transition={{ duration: 0.9 }}
        className="glass mt-5 rounded-3xl p-8"> {/* prettier-ignore */}
        <div className="mb-8 flex flex-wrap items-end justify-between gap-4">
          <div>
            <p className="font-mono text-[11px] uppercase tracking-[0.22em] text-mute">Does the gap track disease?</p>
            <h3 className="mt-3 font-display text-3xl">Hypertension, diabetes and retinopathy</h3>
          </div>
          {data.dm_years && (
            <p className="font-mono text-[12px] text-mute">
              Diabetes duration: {data.dm_years.effect_per_10_years! > 0 ? "+" : ""}{data.dm_years.effect_per_10_years} y per 10 years
            </p>
          )}
        </div>
        {data.groups ? <GroupChart groups={data.groups} /> : <Pending what="group comparison runs right after the age model" />}
      </motion.div>
    </section>
  );
}
