"use client";

import { motion } from "motion/react";
import type { SiteData } from "@/lib/data";
import { FundusSvg } from "./pipeline/Visuals";

const cards = [
  { t: "Where", h: "Occlusion maps", b: "Blur one patch of the retina at a time and watch the predicted age move. Red regions make the eye look older." },
  { t: "What", h: "12 vessel biomarkers", b: "AutoMorph segments arteries, veins and the optic disc, then measures width, density, tortuosity, branching complexity and the artery-to-vein ratio." },
  { t: "Why", h: "Years per biomarker", b: "Each biomarker is scored against healthy growth charts (z-score), then linked to the gap: how many years of extra retinal age go with 1 SD narrower arteries?" },
  { t: "Proof", h: "Deletion test", b: "If the map is honest, removing the 'important' patches first should change the prediction far more than removing random ones. We check." },
];

export default function Explain({ data }: { data: SiteData }) {
  const lin = data.explain?.linear;
  const max = lin ? Math.max(0.1, ...lin.map((r) => Math.max(Math.abs(r.ci[0] ?? 0), Math.abs(r.ci[1] ?? 0)))) : 1;
  return (
    <section id="explain" className="relative overflow-hidden py-36">
      <div className="pointer-events-none absolute -left-40 top-40 h-[480px] w-[480px] rounded-full bg-ice/5 blur-[140px]" />
      <div className="mx-auto max-w-6xl px-6">
        <p className="mb-6 font-mono text-[11px] uppercase tracking-[0.3em] text-ember">Explainability</p>
        <div className="grid items-end gap-10 md:grid-cols-2">
          <h2 className="font-display text-[clamp(2.4rem,5vw,4.4rem)] leading-[1.02]">
            Not a black box. <em className="ember-gradient">A second opinion</em> you can inspect.
          </h2>
          <p className="max-w-md text-mute">
            The age model and the vessel measurements are two independent branches looking at the same eye. Because
            they never share information, agreement between them is evidence, not circularity.
          </p>
        </div>

        <div className="mt-16 grid gap-5 md:grid-cols-4">
          {cards.map((c, i) => (
            <motion.div key={c.t} initial={{ opacity: 0, y: 40 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ once: true, margin: "-60px" }}
              transition={{ delay: i * 0.1, duration: 0.8, ease: [0.22, 1, 0.36, 1] }}
              whileHover={{ y: -6 }} className="glass rounded-3xl p-6"> {/* prettier-ignore */}
              <p className="font-mono text-[11px] uppercase tracking-[0.25em] text-ember">{c.t}</p>
              <h3 className="mt-4 text-xl font-medium">{c.h}</h3>
              <p className="mt-3 text-[14px] leading-relaxed text-mute">{c.b}</p>
            </motion.div>
          ))}
        </div>

        <div className="mt-5 grid gap-5 md:grid-cols-[1fr_1.3fr]">
          <motion.div initial={{ opacity: 0, scale: 0.96 }} whileInView={{ opacity: 1, scale: 1 }} viewport={{ once: true }} transition={{ duration: 1 }}
            className="glass relative aspect-square rounded-3xl p-8"> {/* prettier-ignore */}
            <FundusSvg heat />
            <span className="absolute bottom-4 right-5 font-mono text-[10px] uppercase tracking-[0.2em] text-dim">illustration</span>
          </motion.div>
          <motion.div initial={{ opacity: 0, y: 30 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ once: true }} transition={{ duration: 0.9 }}
            className="glass rounded-3xl p-8"> {/* prettier-ignore */}
            <p className="font-mono text-[11px] uppercase tracking-[0.22em] text-mute">Biomarkers vs corrected gap</p>
            <h3 className="mt-3 font-display text-3xl">Years of retinal age per +1 SD</h3>
            {lin ? (
              <div className="mt-8 space-y-3">
                {lin.map((r) => {
                  const c = r.coef ?? 0;
                  const sig = r.p_bh < 0.05;
                  return (
                    <div key={r.biomarker} className="grid grid-cols-[170px_1fr_64px] items-center gap-3 text-[13px]">
                      <span className="text-mute">{r.biomarker}</span>
                      <div className="relative h-2 rounded-full bg-white/5">
                        <span className="absolute left-1/2 top-[-5px] h-[18px] w-px bg-white/20" />
                        <motion.span initial={{ width: 0 }} whileInView={{ width: `${(Math.abs(c) / max) * 50}%` }} viewport={{ once: true }}
                          transition={{ duration: 1 }} style={c < 0 ? { right: "50%" } : { left: "50%" }}
                          className={`absolute top-0 h-full rounded-full ${c < 0 ? "bg-ice" : "bg-ember"} ${sig ? "" : "opacity-40"}`} /> {/* prettier-ignore */}
                      </div>
                      <span className="text-right font-mono">{c > 0 ? "+" : ""}{c.toFixed(2)}</span>
                    </div>
                  );
                })}
                <p className="pt-3 font-mono text-[11px] text-dim">
                  Linear model, patient-clustered SEs{data.explain?.cv_r2 != null ? ` · cross-validated R² ${data.explain.cv_r2}` : ""} · faded = not significant after BH correction. Associations, not causes.
                </p>
              </div>
            ) : (
              <div className="mt-8 space-y-4">
                <p className="text-mute">
                  AutoMorph is measuring vessels image by image on the laptop
                  {data.automorph ? ` (${data.automorph.images_with_features.toLocaleString()} eyes so far)` : ""}. The
                  coefficients appear here automatically once enough eyes are processed.
                </p>
                <span className="inline-flex items-center gap-2 font-mono text-[12px] text-dim">
                  <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-amber" /> vessel analysis in progress
                </span>
              </div>
            )}
            {data.deletion && (
              <p className="mt-6 border-t hairline pt-5 text-[13px] text-mute">
                Deletion test on {data.deletion.n_images} eyes: removing the most-attributed patches first changed the
                prediction more than random removal in {data.deletion.pct_images_important_gt_random.toFixed(0)}% of eyes.
              </p>
            )}
          </motion.div>
        </div>

        {(data.explain?.xgb || data.regions) && (
          <div className="mt-5 grid gap-5 md:grid-cols-2">
            {data.explain?.xgb && <ShapPanel xgb={data.explain.xgb} />}
            {data.regions && <RegionPanel regions={data.regions} />}
          </div>
        )}
      </div>
    </section>
  );
}

type Xgb = NonNullable<NonNullable<SiteData["explain"]>["xgb"]>;

function ShapPanel({ xgb }: { xgb: Xgb }) {
  const top = xgb.shap.filter((s) => s.mean_abs != null).slice(0, 6);
  const max = Math.max(0.01, ...top.map((s) => s.mean_abs ?? 0));
  return (
    <motion.div initial={{ opacity: 0, y: 30 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ once: true }} transition={{ duration: 0.9 }}
      className="glass rounded-3xl p-8"> {/* prettier-ignore */}
      <p className="font-mono text-[11px] uppercase tracking-[0.22em] text-mute">Non-linear check · XGBoost + SHAP</p>
      <h3 className="mt-3 font-display text-3xl">What moves the gap most</h3>
      <div className="mt-8 space-y-3">
        {top.map((s) => (
          <div key={s.feature} className="grid grid-cols-[170px_1fr_64px] items-center gap-3 text-[13px]">
            <span className="text-mute">{s.feature}</span>
            <div className="h-2 rounded-full bg-white/5">
              <motion.span initial={{ width: 0 }} whileInView={{ width: `${((s.mean_abs ?? 0) / max) * 100}%` }} viewport={{ once: true }}
                transition={{ duration: 1 }} className="block h-full rounded-full bg-amber" /> {/* prettier-ignore */}
            </div>
            <span className="text-right font-mono">{(s.mean_abs ?? 0).toFixed(2)} y</span>
          </div>
        ))}
      </div>
      <p className="pt-5 font-mono text-[11px] text-dim">
        Mean |SHAP| in years · cross-validated R² XGBoost {xgb.cv_r2 ?? "–"} vs linear {xgb.linear_cv_r2 ?? "–"} → {xgb.chosen} kept
        {xgb.agreement_rho != null ? ` · rank agreement with the linear model ρ = ${xgb.agreement_rho}` : ""}
      </p>
    </motion.div>
  );
}

const REGION_LABEL: Record<string, string> = { vessel: "All vessels", artery: "Arteries", vein: "Veins", disc: "Optic disc", background: "Background" };

function RegionPanel({ regions }: { regions: NonNullable<SiteData["regions"]> }) {
  const rows = regions.filter((r) => r.enrichment != null);
  const max = Math.max(2, ...rows.map((r) => r.enrichment ?? 0));
  return (
    <motion.div initial={{ opacity: 0, y: 30 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ once: true }} transition={{ duration: 0.9, delay: 0.1 }}
      className="glass rounded-3xl p-8"> {/* prettier-ignore */}
      <p className="font-mono text-[11px] uppercase tracking-[0.22em] text-mute">Occlusion maps × AutoMorph masks</p>
      <h3 className="mt-3 font-display text-3xl">Where the model looks</h3>
      <div className="mt-8 space-y-3">
        {rows.map((r) => {
          const e = r.enrichment ?? 0;
          return (
            <div key={r.region} className="grid grid-cols-[110px_1fr_56px] items-center gap-3 text-[13px]">
              <span className="text-mute">{REGION_LABEL[r.region] ?? r.region}</span>
              <div className="relative h-2 rounded-full bg-white/5">
                <span className="absolute top-[-5px] h-[18px] w-px bg-white/30" style={{ left: `${(1 / max) * 100}%` }} />
                <motion.span initial={{ width: 0 }} whileInView={{ width: `${(e / max) * 100}%` }} viewport={{ once: true }}
                  transition={{ duration: 1 }} className={`block h-full rounded-full ${e > 1 ? "bg-ember" : "bg-ice"}`} /> {/* prettier-ignore */}
              </div>
              <span className="text-right font-mono">×{e.toFixed(2)}</span>
            </div>
          );
        })}
      </div>
      {(() => {
        const v = rows.find((r) => r.region === "vessel")?.enrichment;
        return v != null && v > 0.8 && v < 1.25 ? (
          <p className="pt-6 text-[14px] leading-relaxed text-mute">
            Close to ×1 almost everywhere: the model reads the <span className="text-ink">whole retina</span>, vessels and
            the tissue around them, rather than only the vessel outlines.
          </p>
        ) : null;
      })()}
      <p className="pt-5 font-mono text-[11px] text-dim">
        Share of the age-raising attribution inside a region ÷ the region&apos;s share of the retina (median over {rows[0]?.n_images ?? 0} eyes). ×1 = no
        preference (marker line).
      </p>
    </motion.div>
  );
}
