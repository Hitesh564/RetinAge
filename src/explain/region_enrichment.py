"""Stage 10b: is the "older-looking" attribution concentrated on vessels, the disc, or elsewhere?

For each occluded image and region R in {vessel, artery, vein, disc, background retina}::

    enrichment(R) = (positive attribution inside R / total positive attribution)
                    / (area of R / retina area)

1 = attribution proportional to area; > 1 = the region gets more than its share. High-gap and
low-gap eyes are compared per region (Mann-Whitney). Regions with no mask (e.g. disc not found) are
left out for that image.

Usage::

    python -m src.explain.region_enrichment --config configs/config.yaml
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src import plotting as P
from src.common import get_logger, load_config, stage_parser, start_run_log
from src.explain.occlusion import REGIONS

log = get_logger("stage10.region_enrichment")


def enrichment(heat: np.ndarray, masks: dict[str, np.ndarray]) -> dict[str, float]:
    retina = masks["retina"]
    pos = np.clip(heat, 0, None) * retina
    total, area = pos.sum(), retina.sum()
    out = {}
    for r in REGIONS:
        m = masks[r] & retina
        if total <= 0 or m.sum() == 0:
            out[r] = np.nan
            continue
        out[r] = float((pos[m].sum() / total) / (m.sum() / area))
        out[f"{r}_area_frac"] = float(m.sum() / area)
    return out


def main(argv: list[str] | None = None) -> pd.DataFrame:
    args = stage_parser(__doc__).parse_args(argv)
    cfg = load_config(args.config)
    start_run_log(cfg, __file__)
    index = pd.read_csv(cfg.artefact("occlusion_index", mkdir=False), dtype={"image_id": str})
    rows = []
    for r in index.itertuples():
        z = np.load(cfg.artefact("occlusion_dir") / f"{r.image_id}.npz")
        masks = {k.removeprefix("mask_"): z[k] for k in z.files if k.startswith("mask_")}
        rows.append({"image_id": r.image_id, "group": r.group, "gap_kind": r.gap_kind,
                     "corrected_gap": r.corrected_gap, **enrichment(z["heat"], masks)})  # fmt: skip
    per_image = pd.DataFrame(rows)
    per_image.to_csv(cfg.artefact("region_enrichment_per_image"), index=False)

    summary = []
    for reg in REGIONS:
        hi = per_image.loc[per_image.gap_kind == "high", reg].dropna()
        lo = per_image.loc[per_image.gap_kind == "low", reg].dropna()
        allv = per_image[reg].dropna()
        p = stats.mannwhitneyu(hi, lo).pvalue if len(hi) >= 3 and len(lo) >= 3 else np.nan
        summary.append({"region": reg, "n_images": len(allv), "median_enrichment": allv.median(),
                        "median_high_gap": hi.median(), "median_low_gap": lo.median(),
                        "mw_p_high_vs_low": p})  # fmt: skip
    summary = pd.DataFrame(summary)
    summary.to_csv(cfg.artefact("region_enrichment"), index=False)

    P.apply_style()
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    x = np.arange(len(REGIONS))
    for k, (kind, color) in enumerate((("low", P.BLUE), ("typical", P.MUTED), ("high", P.ORANGE))):
        vals = [per_image.loc[per_image.gap_kind == kind, r].dropna() for r in REGIONS]
        ax.scatter(np.concatenate([np.full(len(v), i + (k - 1) * 0.22) for i, v in enumerate(vals)]),
                   np.concatenate(vals), s=12, alpha=0.5, color=color, edgecolor="none")  # fmt: skip
        ax.scatter(x + (k - 1) * 0.22, [v.median() for v in vals], marker="_", s=260, lw=2.5, color=color,
                   label=f"{kind} gap (median)")  # fmt: skip
    ax.axhline(1, color=P.AXIS, lw=1, ls="--")
    ax.text(
        len(REGIONS) - 0.5, 1, " share = area", va="bottom", ha="right", fontsize=8, color=P.INK_2
    )
    ax.set_xticks(x, ["vessels", "arteries", "veins", "optic disc", "background retina"])
    ax.set_ylabel("Attribution enrichment")
    ax.set_title("Where the 'older-looking' signal sits", loc="left")
    ax.legend(loc="upper right")
    P.footnote(fig, f"Occlusion (positive = looks older) on {len(per_image)} AutoMorph-processed eyes; "
                    "enrichment = share of positive attribution / share of retina area.")  # fmt: skip
    fig.tight_layout()
    P.save(fig, cfg.artefact("fig_region_enrichment"))
    with pd.option_context("display.float_format", "{:.3g}".format):
        print("\n" + summary.to_string(index=False))
    return summary


if __name__ == "__main__":
    main()
