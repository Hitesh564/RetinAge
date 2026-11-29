"""Stage 10c: are the occlusion maps faithful? The deletion test.

For each occluded image: split the 224x224 input into a grid of 32x32 patches, rank them by summed
attribution |heat|, then blur the top 0, 5, 10, ..., 50% of patches (same blurred baseline as the
occlusion) and record |change in predicted age|. Compare with random patch orders (mean of 5 seeds).
If the map is faithful, removing the "important" patches first changes the prediction much more than
removing random ones, i.e. its curve and area under the curve are clearly larger.

Usage::

    python -m src.explain.deletion_test --config configs/config.yaml
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src import plotting as P
from src.age_model.preprocess import normalise
from src.age_model.torch_age_model import load_torch_age_model
from src.common import get_logger, load_config, stage_parser, start_run_log
from src.explain.occlusion import blurred_baseline

log = get_logger("stage10.deletion_test")
FRACTIONS = np.round(np.arange(0, 0.51, 0.05), 2)
N_RANDOM = 5


def patch_grid(size: int, patch: int) -> list[tuple[slice, slice]]:
    return [
        (slice(i, i + patch), slice(j, j + patch))
        for i in range(0, size, patch)
        for j in range(0, size, patch)
    ]


def deletion_inputs(x: torch.Tensor, base: torch.Tensor, order: list[int], grid) -> torch.Tensor:
    """Batch of inputs with the first k% of `order` patches replaced by the baseline, per fraction."""
    out = []
    for f in FRACTIONS:
        xi = x.clone()
        for p in order[: int(round(f * len(order)))]:
            ys, xs = grid[p]
            xi[..., ys, xs] = base[..., ys, xs]
        out.append(xi)
    return torch.cat(out)


@torch.no_grad()
def curves_for_image(model, image: np.ndarray, heat: np.ndarray, ocfg: dict, seed: int) -> dict:
    x = torch.from_numpy(normalise(image))[None]
    base = blurred_baseline(x, int(ocfg["blur_kernel"]))
    grid = patch_grid(x.shape[-1], int(ocfg["window"]))
    score = [np.abs(heat[ys, xs]).sum() for ys, xs in grid]
    ranked = list(np.argsort(score)[::-1])
    p0 = float(model(x))
    imp = np.abs(model(deletion_inputs(x, base, ranked, grid)).numpy() - p0)
    rng = np.random.default_rng(seed)
    rand = np.mean([np.abs(model(deletion_inputs(x, base, list(rng.permutation(len(grid))), grid)).numpy() - p0)
                    for _ in range(N_RANDOM)], axis=0)  # fmt: skip
    return {"important": imp, "random": rand}


def auc(y: np.ndarray) -> float:
    return float(np.trapezoid(y, FRACTIONS))


def main(argv: list[str] | None = None) -> dict:
    args = stage_parser(__doc__).parse_args(argv)
    cfg = load_config(args.config)
    start_run_log(cfg, __file__)
    ocfg = cfg["occlusion"]
    index = pd.read_csv(cfg.artefact("occlusion_index", mkdir=False), dtype={"image_id": str})
    model = load_torch_age_model(cfg, "cpu")

    rows, imp_all, rand_all = [], [], []
    for k, r in enumerate(index.itertuples()):
        z = np.load(cfg.artefact("occlusion_dir") / f"{r.image_id}.npz")
        c = curves_for_image(model, z["image"], z["heat"], ocfg, seed=k)
        imp_all.append(c["important"])
        rand_all.append(c["random"])
        rows.append({"image_id": r.image_id, "group": r.group, "gap_kind": r.gap_kind,
                     "auc_important": auc(c["important"]), "auc_random": auc(c["random"])})  # fmt: skip
        log.info("[%d/%d] %s AUC important %.3f vs random %.3f", k + 1, len(index), r.image_id,
                 rows[-1]["auc_important"], rows[-1]["auc_random"])  # fmt: skip
    per_image = pd.DataFrame(rows)
    per_image.to_csv(cfg.artefact("deletion_per_image"), index=False)

    imp, rand = np.array(imp_all), np.array(rand_all)
    from scipy import stats

    w = (
        stats.wilcoxon(per_image["auc_important"], per_image["auc_random"])
        if len(per_image) >= 6
        else None
    )
    summary = {
        "n_images": int(len(per_image)),
        "fractions": FRACTIONS.tolist(),
        "mean_abs_change_important": imp.mean(0).round(4).tolist(),
        "mean_abs_change_random": rand.mean(0).round(4).tolist(),
        "auc_important_mean": float(per_image["auc_important"].mean()),
        "auc_random_mean": float(per_image["auc_random"].mean()),
        "pct_images_important_gt_random": float(
            100 * (per_image["auc_important"] > per_image["auc_random"]).mean()
        ),
        "wilcoxon_p": float(w.pvalue) if w is not None else None,
    }
    cfg.artefact("deletion_summary").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    P.apply_style()
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for curves, name, color in (
        (imp, "most-attributed patches first", P.BLUE),
        (rand, f"random order (mean of {N_RANDOM})", P.MUTED),
    ):
        m = curves.mean(0)
        se = curves.std(0, ddof=1) / np.sqrt(len(curves)) if len(curves) > 1 else 0 * m
        ax.plot(
            100 * FRACTIONS, m, color=color, marker="o", ms=4, label=f"{name}: AUC {auc(m):.2f}"
        )
        ax.fill_between(
            100 * FRACTIONS, m - 1.96 * se, m + 1.96 * se, color=color, alpha=0.15, lw=0
        )
    ax.set_xlabel("Patches blurred (%)")
    ax.set_ylabel("|Change in predicted age| (years)")
    ax.set_title("Deletion test: are the occlusion maps faithful?", loc="left")
    ax.legend(loc="upper left")
    p_txt = (
        f", Wilcoxon p = {summary['wilcoxon_p']:.2g}" if summary["wilcoxon_p"] is not None else ""
    )
    P.footnote(fig, f"{summary['n_images']} eyes; bands = 95% CI of the mean{p_txt}.")
    fig.tight_layout()
    P.save(fig, cfg.artefact("fig_deletion_curve"))
    log.info("AUC important %.3f vs random %.3f (%.0f%% of images important > random)",
             summary["auc_important_mean"], summary["auc_random_mean"], summary["pct_images_important_gt_random"])  # fmt: skip
    return summary


if __name__ == "__main__":
    main()
