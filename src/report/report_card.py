"""Stage 12: one-page report card per eye (research prototype, not a diagnosis).

``make_report(image_id)`` gathers what the pipeline already computed and returns a dict + figure:

* image quality status (dataset label; AutoMorph processed or not);
* retinal age, chronological age, bias-corrected gap with the healthy normal range (+-1.96 SD);
* a flag if the gap is outside that range;
* biomarkers with |z| > 2 (normative growth charts) and the top 3 contributors to the gap
  (linear coefficient x z, in years; associations, not causes);
* the occlusion heatmap over the vessel mask, when Stage 10 ran on this eye.

Usage::

    python -m src.report.report_card --config configs/config.yaml --image-id img01915
    python -m src.report.report_card --config configs/config.yaml --showcase 12
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cached_property

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import plotting as P
from src.common import HEALTHY_TEST, Config, get_logger, load_config, stage_parser, start_run_log
from src.explain.common_features import label

log = get_logger("stage12.report_card")
DISCLAIMER = "Research prototype - not a diagnosis. Biomarkers are associated with the gap, not causes of it."


@dataclass
class ReportSources:
    """Lazy access to every table a report card needs (loaded once per process)."""

    cfg: Config

    @cached_property
    def gaps(self) -> pd.DataFrame:
        return pd.read_csv(
            self.cfg.artefact("gaps", mkdir=False), dtype={"image_id": str}
        ).set_index("image_id")

    @cached_property
    def bias(self) -> dict:
        return json.loads(
            self.cfg.artefact("bias_correction", mkdir=False).read_text(encoding="utf-8")
        )

    @cached_property
    def biomarkers(self) -> pd.DataFrame | None:
        p = self.cfg.artefact("gaps_biomarkers", mkdir=False)
        return pd.read_csv(p, dtype={"image_id": str}).set_index("image_id") if p.exists() else None

    @cached_property
    def coefs(self) -> pd.Series | None:
        p = self.cfg.artefact("gap_linear_coefficients", mkdir=False)
        if not p.exists():
            return None
        c = pd.read_csv(p)
        return c[c.feature_set == "core"].set_index("biomarker")["coef_years_per_sd"]


def make_report(image_id: str, src: ReportSources) -> dict:
    if image_id not in src.gaps.index:
        raise KeyError(f"{image_id} has no prediction (unusable image or not in the master table)")
    g = src.gaps.loc[image_id]
    sd = src.bias["healthy_test"]["corrected_gap_sd"]
    lo, hi = -1.96 * sd, 1.96 * sd
    gap = float(g["corrected_gap"])
    rep = {
        "image_id": image_id,
        "dataset": g["dataset"],
        "split": g["split"],
        "quality_ok": bool(g["quality_ok"]),
        "chronological_age": float(g["age"]),
        "retinal_age": float(g["corrected_pred_age"]),
        "retinal_age_raw_model": float(g["pred_age"]),
        "corrected_gap": gap,
        "normal_range": [lo, hi],
        "outside_normal_range": bool(gap < lo or gap > hi),
        "conditions": {k: bool(g[k] == 1) for k in ("htn", "dm") if k in g},
        "automorph": False,
        "flagged_biomarkers": [],
        "top_contributors": [],
        "disclaimer": DISCLAIMER,
    }
    bio = src.biomarkers
    if bio is not None and image_id in bio.index:
        b = bio.loc[image_id]
        rep["automorph"] = True
        zcols = [c for c in bio.columns if c.startswith("z_")]
        rep["flagged_biomarkers"] = [
            {"biomarker": label(c), "z": round(float(b[c]), 2)}
            for c in zcols
            if pd.notna(b[c]) and abs(b[c]) > 2
        ]
        if src.coefs is not None:
            contrib = {
                c: float(src.coefs[c] * b[c]) for c in src.coefs.index if c in b and pd.notna(b[c])
            }
            top = sorted(contrib.items(), key=lambda kv: abs(kv[1]), reverse=True)[:3]
            rep["top_contributors"] = [{"biomarker": label(c), "years": round(v, 2), "z": round(float(b[c]), 2)}
                                       for c, v in top]  # fmt: skip
    return rep


def plot_report(rep: dict, cfg: Config, path) -> None:
    P.apply_style()
    occ = cfg.artefact("occlusion_dir", mkdir=False) / f"{rep['image_id']}.npz"
    fig = plt.figure(figsize=(11, 6.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[0.55, 1.45], width_ratios=[1, 1, 1.25])

    ax_img, ax_heat = fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[:, 1])
    if occ.exists():
        z = np.load(occ)
        heat, lim = z["heat"], float(np.abs(z["heat"]).max()) or 1.0
        ax_img.imshow(z["image"])
        ax_heat.imshow(z["image"])
        ax_heat.imshow(
            np.ma.masked_where(heat <= 0, heat), cmap="Reds", alpha=0.55, vmin=0, vmax=lim
        )
        ax_heat.contour(z["mask_vessel"], levels=[0.5], colors=[P.BLUE], linewidths=0.4)
        ax_heat.set_title("Looks older here (red) + vessels (blue)", loc="left", fontsize=9)
    else:
        from src.age_model.preprocess import apply_geometry, compute_geometry, load_rgb

        table = pd.read_csv(
            cfg.artefact("master_table", mkdir=False), dtype={"image_id": str}
        ).set_index("image_id")
        img = load_rgb(cfg.data_path(table.loc[rep["image_id"], "image_path"]))
        if img is not None:
            ax_img.imshow(apply_geometry(img, compute_geometry(img, 448)))
        ax_heat.text(
            0.5, 0.5, "no occlusion map\nfor this eye", ha="center", va="center", color=P.MUTED
        )
    ax_img.set_title(f"{rep['image_id']} ({rep['dataset'].upper()})", loc="left", fontsize=9)
    for a in (ax_img, ax_heat):
        a.set_axis_off()

    ax_gap = fig.add_subplot(gs[0, 2])
    lo, hi = rep["normal_range"]
    ax_gap.axvspan(lo, hi, color=P.GRID, lw=0)
    ax_gap.axvline(0, color=P.AXIS, lw=1)
    color = P.ORANGE if rep["outside_normal_range"] else P.BLUE
    ax_gap.scatter([rep["corrected_gap"]], [0], s=120, color=color, zorder=3)
    span = max(abs(lo), abs(hi), abs(rep["corrected_gap"])) * 1.25
    ax_gap.set_xlim(-span, span)
    ax_gap.set_yticks([])
    ax_gap.grid(False)
    ax_gap.set_xlabel("Corrected retinal age gap (years); grey = healthy normal range")
    flag = "OUTSIDE normal range" if rep["outside_normal_range"] else "within normal range"
    ax_gap.set_title(f"Retinal age {rep['retinal_age']:.1f} y | real age {rep['chronological_age']:.0f} y\n"
                     f"gap {rep['corrected_gap']:+.1f} y ({flag})", loc="left", fontsize=10)  # fmt: skip

    ax_txt = fig.add_subplot(gs[1, 2])
    ax_txt.set_axis_off()
    lines = []
    conds = [k.upper() for k, v in rep["conditions"].items() if v]
    lines.append(f"Recorded conditions: {', '.join(conds) if conds else 'none'}")
    lines.append(f"Image quality: {'usable' if rep['quality_ok'] else 'NOT usable'}")
    if rep["automorph"]:
        lines.append("Top contributors to the gap (years):")
        lines += [
            f"  {c['biomarker']}: {c['years']:+.2f}  (z {c['z']:+.1f})"
            for c in rep["top_contributors"]
        ] or ["  -"]
        lines.append("Biomarkers outside the norm (|z| > 2):")
        lines += [f"  {f['biomarker']}: z {f['z']:+.1f}" for f in rep["flagged_biomarkers"]] or [
            "  none"
        ]
    else:
        lines.append("Vessel biomarkers: not measured for this eye")
    ax_txt.text(0, 1, "\n".join(lines), va="top", fontsize=9, color=P.INK, family="monospace")
    fig.text(0.01, 0.005, DISCLAIMER, fontsize=8, color=P.MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    P.save(fig, path)


def showcase_ids(src: ReportSources, cfg: Config, n: int) -> list[str]:
    """Eyes with occlusion maps first (healthy test + disease, high/low/typical), then any with biomarkers."""
    idx = cfg.artefact("occlusion_index", mkdir=False)
    ids = []
    if idx.exists():
        occ = pd.read_csv(idx, dtype={"image_id": str})
        ids = (
            occ.sort_values(["group", "gap_kind"])
            .groupby(["group", "gap_kind"])
            .head(2)["image_id"]
            .tolist()
        )
    if len(ids) < n and src.biomarkers is not None:
        more = src.biomarkers[src.biomarkers["split"] == HEALTHY_TEST].index.difference(ids)
        ids += list(more[: n - len(ids)])
    return ids[:n]


def main(argv: list[str] | None = None) -> list[dict]:
    parser = stage_parser(__doc__)
    parser.add_argument("--image-id", nargs="*", default=[])
    parser.add_argument("--showcase", type=int, default=0, help="also make N showcase cards")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    start_run_log(cfg, __file__)
    src = ReportSources(cfg)
    ids = list(args.image_id) + (showcase_ids(src, cfg, args.showcase) if args.showcase else [])
    out_dir = cfg.artefact("report_cards_dir")
    reports = []
    for image_id in dict.fromkeys(ids):
        rep = make_report(image_id, src)
        plot_report(rep, cfg, out_dir / f"{image_id}.png")
        (out_dir / f"{image_id}.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        reports.append(rep)
        log.info("%s: retinal age %.1f, real %.0f, gap %+.1f%s", image_id, rep["retinal_age"], rep["chronological_age"],
                 rep["corrected_gap"], "  [outside normal range]" if rep["outside_normal_range"] else "")  # fmt: skip
    return reports


if __name__ == "__main__":
    main()
