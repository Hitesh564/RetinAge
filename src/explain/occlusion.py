"""Stage 10a: WHERE does the age model look? Occlusion maps on AutoMorph-processed images.

* **Image set:** AutoMorph-processed eyes from healthy_test, hypertension and diabetes; within each
  group the highest-gap, lowest-gap and most typical eyes (``--n`` images in total).
* **Alignment:** the RETFound input is AutoMorph's own preprocessed image (``Results/M0/images``), put
  through the same crop + letterbox as Stage 3. The identical geometry is applied to AutoMorph's masks
  (nearest neighbour), so heatmap and masks line up pixel for pixel.
* **Occlusion** (Captum): 32x32 window, stride 16, baseline = a blurred copy of the image (not black).
  ``heat = attribution summed over channels``, in **years**: positive = this region makes the eye look
  OLDER. Model = frozen RETFound + ridge folded into one torch module (no flip TTA).

Per image, ``outputs/explain/occlusion/<image_id>.npz`` keeps the input, heatmap and aligned masks
(reused by region_enrichment, deletion_test and the report card).

Usage::

    python -m src.explain.occlusion --config configs/config.yaml --n 60
"""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torchvision.transforms.functional as TF
from captum.attr import Occlusion

from src.age_model.preprocess import (
    apply_geometry,
    compute_geometry,
    load_rgb,
    normalise,
)
from src.age_model.torch_age_model import TorchAgeModel, load_torch_age_model
from src.analysis.disease_groups import group_masks
from src.common import (
    DISEASE_POOL,
    HEALTHY_TEST,
    Config,
    get_logger,
    load_config,
    stage_parser,
    start_run_log,
)

log = get_logger("stage10.occlusion")
REGIONS = ("vessel", "artery", "vein", "disc", "background")


# --------------------------------------------------------------------------- AutoMorph files


def automorph_index(cfg: Config) -> pd.DataFrame:
    """image_id -> AutoMorph run folder, for every image with an M0 image and a vessel mask."""
    rows = []
    for run in sorted((cfg.artefact("automorph_dir") / "runs").glob("*")):
        res = run / "Results"
        for p in (res / "M0" / "images").glob("*.png"):
            if (res / "M2" / "binary_vessel" / "raw_binary" / p.name).exists():
                rows.append({"image_id": p.stem, "run": str(run)})
    df = pd.DataFrame(rows, columns=["image_id", "run"])
    return df.drop_duplicates("image_id", keep="last")


def _read_mask(path: Path) -> np.ndarray | None:
    im = cv2.imread(str(path), cv2.IMREAD_COLOR)
    return None if im is None else im[:, :, ::-1]  # RGB


def load_masks(run: Path, image_id: str, shape: tuple[int, int]) -> dict[str, np.ndarray]:
    """Binary masks at the M0 image's resolution. Missing ones are returned as all-False."""
    res = run / "Results" / "M2"
    h, w = shape
    out = {}

    def fit(m):
        return (
            m if m.shape[:2] == (h, w) else cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        )

    v = _read_mask(res / "binary_vessel" / "raw_binary" / f"{image_id}.png")
    out["vessel"] = fit(v).max(axis=2) > 127 if v is not None else np.zeros((h, w), bool)
    av = _read_mask(res / "artery_vein" / "raw" / f"{image_id}.png")
    if av is not None:  # AutoMorph colours: arteries red, veins blue (crossings may be green)
        av = fit(av).astype(int)
        out["artery"] = (av[..., 0] > 127) & (av[..., 0] > av[..., 2])
        out["vein"] = (av[..., 2] > 127) & (av[..., 2] >= av[..., 0])
    else:
        out["artery"] = out["vein"] = np.zeros((h, w), bool)
    disc = None
    for sub in ("optic_disc_cup/raw", "optic_disc_cup/resized", "optic_disc_cup"):
        p = res / sub / f"{image_id}.png"
        if p.exists():
            disc = _read_mask(p)
            break
    out["disc"] = fit(disc).max(axis=2) > 0 if disc is not None else np.zeros((h, w), bool)
    return out


# --------------------------------------------------------------------------- selection


def select_images(gaps: pd.DataFrame, available: set[str], n: int) -> pd.DataFrame:
    df = gaps[gaps["image_id"].isin(available)].dropna(subset=["sex"])
    pool = df[df["split"] == DISEASE_POOL]
    masks = group_masks(pool)
    groups = {"healthy": df[df["split"] == HEALTHY_TEST], "hypertension": pool[masks["Hypertension"]],
              "diabetes": pool[masks["Diabetes"]]}  # fmt: skip
    per_cell = max(1, n // 9)
    picked = []
    for g, d in groups.items():
        if d.empty:
            continue
        d = d.sort_values("corrected_gap")
        med = d["corrected_gap"].median()
        cells = {"high": d.tail(per_cell), "low": d.head(per_cell),
                 "typical": d.iloc[(d["corrected_gap"] - med).abs().argsort()[:per_cell]]}  # fmt: skip
        for kind, rows in cells.items():
            picked.append(rows.assign(group=g, gap_kind=kind))
    out = pd.concat(picked).drop_duplicates("image_id")
    return out.reset_index(drop=True)


# --------------------------------------------------------------------------- occlusion


def blurred_baseline(x: torch.Tensor, kernel: int) -> torch.Tensor:
    return TF.gaussian_blur(x, kernel_size=[kernel, kernel], sigma=kernel / 6)


def occlusion_map(model: TorchAgeModel, x: torch.Tensor, ocfg: dict, batch: int = 16) -> np.ndarray:
    w, s = int(ocfg["window"]), int(ocfg["stride"])
    attr = Occlusion(model).attribute(
        x, baselines=blurred_baseline(x, int(ocfg["blur_kernel"])),
        sliding_window_shapes=(3, w, w), strides=(3, s, s), perturbations_per_eval=batch,
    )  # fmt: skip
    return attr.sum(1)[0].detach().cpu().numpy().astype(np.float32)


def prepare(
    run: Path, image_id: str, size: int
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    img = load_rgb(run / "Results" / "M0" / "images" / f"{image_id}.png")
    if img is None:
        raise FileNotFoundError(f"M0 image for {image_id} not readable")
    g = compute_geometry(img, size)
    small = apply_geometry(img, g)
    masks = {
        k: apply_geometry(m.astype(np.uint8), g, nearest=True) > 0
        for k, m in load_masks(run, image_id, img.shape[:2]).items()
    }
    retina = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY) > 10
    masks["retina"] = retina
    masks["background"] = retina & ~masks["vessel"] & ~masks["disc"]
    return small, normalise(small), masks


def plot_examples(table: pd.DataFrame, out_dir: Path, path, k: int = 6) -> None:
    """Original | occlusion heatmap | overlay with the AutoMorph vessel mask, for k eyes."""
    import matplotlib.pyplot as plt

    from src import plotting as P

    P.apply_style()
    picks = pd.concat([table[table.gap_kind == "high"].nlargest(k // 2, "corrected_gap"),
                       table[table.gap_kind == "low"].nsmallest(k - k // 2, "corrected_gap")])  # fmt: skip
    fig, axes = plt.subplots(len(picks), 3, figsize=(9, 3.0 * len(picks)), squeeze=False)
    for row, r in zip(axes, picks.itertuples(), strict=True):
        z = np.load(out_dir / f"{r.image_id}.npz")
        img, heat, vessel = z["image"], z["heat"], z["mask_vessel"]
        lim = float(np.abs(heat).max()) or 1.0
        row[0].imshow(img)
        row[0].set_title(
            f"{r.image_id} | {r.group}, gap {r.corrected_gap:+.1f} y", loc="left", fontsize=9
        )
        im = row[1].imshow(heat, cmap=P.DIVERGING, vmin=-lim, vmax=lim)
        row[1].set_title("occlusion (red = looks older)", loc="left", fontsize=9)
        fig.colorbar(im, ax=row[1], fraction=0.046, label="years")
        row[2].imshow(img)
        row[2].imshow(
            np.ma.masked_where(heat <= 0, heat), cmap="Reds", alpha=0.55, vmin=0, vmax=lim
        )
        row[2].contour(vessel, levels=[0.5], colors=[P.BLUE], linewidths=0.4)
        row[2].set_title("positive attribution + vessel mask (blue)", loc="left", fontsize=9)
        for a in row:
            a.set_axis_off()
    fig.tight_layout()
    P.save(fig, path)


def main(argv: list[str] | None = None) -> pd.DataFrame:
    parser = stage_parser(__doc__)
    parser.add_argument(
        "--n", type=int, default=None, help="number of images (default occlusion.n_images)"
    )
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    start_run_log(cfg, __file__)
    ocfg = cfg["occlusion"]
    n = args.n or int(ocfg["n_images"])
    size = int(cfg["embeddings"]["image_size"])

    idx = automorph_index(cfg)
    gaps = pd.read_csv(cfg.artefact("gaps", mkdir=False), dtype={"image_id": str})
    sel = select_images(gaps, set(idx["image_id"]), n).merge(idx, on="image_id")
    log.info(
        "Occlusion on %d AutoMorph-processed images (%s)",
        len(sel),
        sel.groupby(["group", "gap_kind"]).size().to_dict(),
    )

    out_dir = cfg.artefact("occlusion_dir")
    model = load_torch_age_model(cfg, "cpu" if not torch.cuda.is_available() else "cuda")
    device = next(model.parameters()).device
    rows = []
    for i, r in sel.iterrows():
        path = out_dir / f"{r.image_id}.npz"
        t0 = time.time()
        small, x_np, masks = prepare(Path(r.run), r.image_id, size)
        if not path.exists():
            x = torch.from_numpy(x_np)[None].to(device)
            with torch.no_grad():
                pred = float(model(x))
            heat = occlusion_map(model, x, ocfg)
            np.savez_compressed(
                path,
                image=small,
                heat=heat,
                pred_age=pred,
                **{f"mask_{k}": v for k, v in masks.items()},
            )
        z = np.load(path)
        rows.append({**r.drop("run").to_dict(), "pred_age_no_tta": float(z["pred_age"]),
                     "heat_pos_sum": float(np.clip(z["heat"], 0, None).sum()), "seconds": round(time.time() - t0, 1)})  # fmt: skip
        log.info("[%d/%d] %s (%s, %s gap %+.1f y): %.0f s", i + 1, len(sel), r.image_id, r.group, r.gap_kind,
                 r.corrected_gap, time.time() - t0)  # fmt: skip
    table = pd.DataFrame(rows)
    table.to_csv(cfg.artefact("occlusion_index"), index=False)
    if len(table):
        plot_examples(table, out_dir, cfg.artefact("fig_occlusion_examples"))
    return table


if __name__ == "__main__":
    main()
