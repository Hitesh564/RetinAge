"""Approach C: RETFound with the last blocks unfrozen (linear probe, then fine-tune). GPU stage.

Same architecture as approach A (RETFound global-pool feature -> linear head), so the only difference
between A and C is whether the last blocks adapt to this data.

1. **Linear probe.** Frozen features of healthy_train -> ridge (alpha by GroupKFold on patients) ->
   folded into the linear head. Fine-tuning therefore starts from A's solution instead of a random
   head, which avoids distorting the pretrained features early on (LP-FT, Kumar et al., ICLR 2022).
2. **Fine-tune.** Unfreeze the last ``unfreeze_blocks`` blocks + head; AdamW with a smaller learning
   rate for the backbone, warmup + cosine schedule, Huber loss in years, fp16 on CUDA, light
   augmentation. Early stopping on **healthy_val** MAE; healthy_test is never looked at in training.
3. **Predict** every image with the best epoch (flip TTA, as in A). Outputs use the ``_finetune`` tag,
   so Stages 5-6 run unchanged with ``--model finetune``.

Usage::

    python -m src.age_model.finetune_retfound --config configs/server.yaml
"""

from __future__ import annotations

import json
import math
import time

import numpy as np
import pandas as pd
import torch
import torchvision.transforms.v2 as T
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.age_model.extract_embeddings import FundusDataset, pick_device
from src.age_model.fit_ridge import fit_alpha, split_metrics, subgroup_metrics
from src.age_model.preprocess import IMAGENET_MEAN, IMAGENET_STD
from src.age_model.retfound import RetfoundFeature, embed_batch, load_retfound_feature
from src.age_model.torch_age_model import TorchAgeModel, fold_pipeline
from src.common import (
    HEALTHY_TEST,
    HEALTHY_TRAIN,
    HEALTHY_VAL,
    Config,
    get_logger,
    load_config,
    set_seed,
    stage_parser,
    start_run_log,
)

log = get_logger("approachC.finetune")
TAG = "finetune"

_MEAN = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
_STD = torch.tensor(IMAGENET_STD).view(3, 1, 1)


# --------------------------------------------------------------------------- data


def load_uint8_cache(paths: list[str], size: int, workers: int) -> tuple[torch.Tensor, np.ndarray]:
    """Decode + letterbox once (parallel), keep uint8 in RAM: (N, 3, size, size) and ok flags."""
    ds = FundusDataset(paths, size)
    loader = DataLoader(ds, batch_size=64, num_workers=workers, shuffle=False)
    imgs, oks = [], []
    for x, ok in loader:  # x is normalised float; undo to uint8 to keep RAM small
        u8 = ((x * _STD + _MEAN).clamp(0, 1) * 255).round().to(torch.uint8)
        imgs.append(u8)
        oks.append(ok.numpy())
    return torch.cat(imgs), np.concatenate(oks)


class AugmentedFundus(Dataset):
    """uint8 cached images -> augmented, normalised float tensors + age."""

    def __init__(self, images: torch.Tensor, ages: np.ndarray, aug: dict | None):
        self.images, self.ages = images, torch.as_tensor(ages, dtype=torch.float32)
        ops = []
        if aug:
            if aug.get("hflip"):
                ops.append(T.RandomHorizontalFlip())
            ops.append(
                T.RandomAffine(
                    degrees=aug.get("rotate_deg", 0), scale=tuple(aug.get("scale", (1, 1)))
                )
            )
            ops.append(
                T.ColorJitter(brightness=aug.get("brightness", 0), contrast=aug.get("contrast", 0))
            )
        self.tf = T.Compose(ops) if ops else None

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, i: int):
        x = self.images[i]
        if self.tf is not None:
            x = self.tf(x)
        x = (x.float() / 255.0 - _MEAN) / _STD
        return x, self.ages[i]


# --------------------------------------------------------------------------- model


def set_trainable(model: TorchAgeModel, n_blocks: int) -> list[str]:
    """Freeze everything, then unfreeze the last n blocks and the head. Returns trainable names."""
    model.requires_grad_(False)
    blocks = model.feature.encoder.blocks
    if not 0 <= n_blocks <= len(blocks):
        raise ValueError(f"unfreeze_blocks={n_blocks} but the encoder has {len(blocks)} blocks")
    for blk in list(blocks)[len(blocks) - n_blocks :]:
        blk.requires_grad_(True)
    model.head.requires_grad_(True)
    return [n for n, p in model.named_parameters() if p.requires_grad]


def make_optimizer(model: TorchAgeModel, fcfg: dict) -> torch.optim.Optimizer:
    head = [p for p in model.head.parameters() if p.requires_grad]
    backbone = [p for p in model.feature.parameters() if p.requires_grad]
    decay = [p for p in backbone if p.ndim > 1]
    no_decay = [p for p in backbone if p.ndim <= 1]  # biases and LayerNorm weights
    return torch.optim.AdamW(
        [
            {"params": decay, "lr": fcfg["lr_backbone"], "weight_decay": fcfg["weight_decay"]},
            {"params": no_decay, "lr": fcfg["lr_backbone"], "weight_decay": 0.0},
            {"params": head, "lr": fcfg["lr_head"], "weight_decay": 0.0},
        ]
    )


def lr_lambda(total_steps: int, warmup_steps: int):
    def f(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    return f


# --------------------------------------------------------------------------- phases


@torch.no_grad()
def frozen_features(
    feature: RetfoundFeature, images: torch.Tensor, device, batch: int
) -> np.ndarray:
    feature.eval()
    out = []
    for i in range(0, len(images), batch):
        x = (images[i : i + batch].float() / 255.0 - _MEAN) / _STD
        out.append(embed_batch(feature, x.to(device), flip_tta=False).cpu().numpy())
    return np.concatenate(out)


def linear_probe(
    feature, train_imgs, train_df, rcfg, device, batch
) -> tuple[np.ndarray, float, dict]:
    t0 = time.time()
    X = frozen_features(feature, train_imgs, device, batch)
    search = fit_alpha(X, train_df["age"].to_numpy(float), train_df["patient_uid"].to_numpy(),
                       rcfg["alphas"], rcfg["cv_folds"])  # fmt: skip
    w, b = fold_pipeline(search.best_estimator_)
    info = {"lp_alpha": float(search.best_params_["ridge__alpha"]), "lp_cv_mae": float(-search.best_score_),
            "lp_seconds": round(time.time() - t0, 1)}  # fmt: skip
    log.info("Linear probe: alpha %g, grouped-CV MAE %.2f y", info["lp_alpha"], info["lp_cv_mae"])
    return w, b, info


@torch.no_grad()
def evaluate(
    model: TorchAgeModel, images: torch.Tensor, ages: np.ndarray, device, batch: int
) -> float:
    model.eval()
    preds = []
    for i in range(0, len(images), batch):
        x = ((images[i : i + batch].float() / 255.0 - _MEAN) / _STD).to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            preds.append(model(x).float().cpu().numpy())
    return float(np.mean(np.abs(np.concatenate(preds) - ages)))


def finetune(
    model, train_imgs, train_ages, val_imgs, val_ages, fcfg, device
) -> tuple[dict, pd.DataFrame]:
    loader = DataLoader(
        AugmentedFundus(train_imgs, train_ages, fcfg.get("augment")),
        batch_size=fcfg["batch_size"], shuffle=True, drop_last=True,
        num_workers=fcfg["num_workers"], pin_memory=device.type == "cuda",
        persistent_workers=fcfg["num_workers"] > 0,
    )  # fmt: skip
    opt = make_optimizer(model, fcfg)
    steps = fcfg["epochs"] * len(loader)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lr_lambda(steps, fcfg["warmup_epochs"] * len(loader))
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    loss_fn = nn.HuberLoss(delta=fcfg["huber_delta"])
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    trainable = [p for p in model.parameters() if p.requires_grad]

    def snapshot() -> dict:  # only the parameters that change (not the whole frozen ViT-L)
        params = dict(model.named_parameters())
        return {n: params[n].detach().clone() for n in names}

    best_mae = evaluate(model, val_imgs, val_ages, device, fcfg["batch_size"])
    best_state, best_epoch, bad = snapshot(), 0, 0
    history = [{"epoch": 0, "train_loss": np.nan, "val_mae": best_mae, "seconds": 0.0}]
    log.info("epoch  0 (linear probe head) | val MAE %.3f", best_mae)

    for epoch in range(1, fcfg["epochs"] + 1):
        t0, total, n = time.time(), 0.0, 0
        model.train()
        model.feature.encoder.blocks[
            : len(model.feature.encoder.blocks) - fcfg["unfreeze_blocks"]
        ].eval()
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                loss = loss_fn(model(x).float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            total, n = total + loss.item() * len(y), n + len(y)
        val_mae = evaluate(model, val_imgs, val_ages, device, fcfg["batch_size"])
        dt = time.time() - t0
        history.append(
            {"epoch": epoch, "train_loss": total / n, "val_mae": val_mae, "seconds": round(dt, 1)}
        )
        improved = val_mae < best_mae - 1e-3
        if improved:
            best_mae, best_epoch, bad = val_mae, epoch, 0
            best_state = snapshot()
        else:
            bad += 1
        log.info("epoch %2d | train loss %.3f | val MAE %.3f%s | %.0f s",
                 epoch, total / n, val_mae, "  *best*" if improved else "", dt)  # fmt: skip
        if bad >= fcfg["patience"]:
            log.info("Early stopping: no val improvement for %d epochs", bad)
            break

    model.load_state_dict(best_state, strict=False)
    return {"best_epoch": best_epoch, "best_val_mae": best_mae}, pd.DataFrame(history)


@torch.no_grad()
def predict_all(
    model: TorchAgeModel, cfg: Config, df: pd.DataFrame, device, flip_tta: bool
) -> np.ndarray:
    model.eval()
    e, fcfg = cfg["embeddings"], cfg["finetune"]
    paths = [str(cfg.data_path(p)) for p in df["image_path"]]
    loader = DataLoader(FundusDataset(paths, int(e["image_size"])), batch_size=fcfg["batch_size"] * 2,
                        num_workers=fcfg["num_workers"], shuffle=False)  # fmt: skip
    preds = []
    for x, ok in loader:
        x = x.to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            p = model(x).float()
            if flip_tta:
                p = 0.5 * (p + model(torch.flip(x, dims=[3])).float())
        p = p.cpu().numpy()
        p[~ok.numpy()] = np.nan
        preds.append(p)
    return np.concatenate(preds)


def plot_history(history: pd.DataFrame, best_epoch: int, path) -> None:
    import matplotlib.pyplot as plt

    from src import plotting as P

    P.apply_style()
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.plot(
        history["epoch"],
        history["val_mae"],
        color=P.BLUE,
        marker="o",
        ms=5,
        label="healthy val MAE",
    )
    ax.axvline(best_epoch, color=P.AXIS, lw=1, ls="--")
    ax.text(
        best_epoch,
        ax.get_ylim()[1],
        f" best epoch {best_epoch}",
        va="top",
        fontsize=8,
        color=P.INK_2,
    )
    ax.set_xlabel("Epoch (0 = linear-probe head, before fine-tuning)")
    ax.set_ylabel("MAE (years)")
    ax.set_title("Fine-tuning RETFound: validation MAE", loc="left")
    fig.tight_layout()
    P.save(fig, path)


def main(argv: list[str] | None = None) -> dict:
    parser = stage_parser(__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=None, help="override finetune.epochs")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    start_run_log(cfg, __file__)
    fcfg = dict(cfg["finetune"])
    if args.epochs is not None:
        fcfg["epochs"] = args.epochs
    set_seed(cfg["splits"]["seed"])
    device = pick_device(args.device)
    log.info(
        "Device: %s%s",
        device,
        f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else "",
    )
    t_start = time.time()

    df = pd.read_csv(cfg.artefact("master_table", mkdir=False), dtype={"image_id": str})
    size = int(cfg["embeddings"]["image_size"])
    sets = {}
    for split in (HEALTHY_TRAIN, HEALTHY_VAL):
        d = df[df["split"] == split].reset_index(drop=True)
        imgs, ok = load_uint8_cache(
            [str(cfg.data_path(p)) for p in d["image_path"]], size, fcfg["num_workers"]
        )
        if (~ok).any():
            log.warning("%s: dropping %d unreadable images", split, int((~ok).sum()))
        sets[split] = (d[ok].reset_index(drop=True), imgs[torch.from_numpy(ok)])
        log.info("%s: %d images cached", split, int(ok.sum()))
    train_df, train_imgs = sets[HEALTHY_TRAIN]
    val_df, val_imgs = sets[HEALTHY_VAL]

    feature = load_retfound_feature(cfg, device)
    w, b, lp_info = linear_probe(
        feature, train_imgs, train_df, cfg["ridge"], device, fcfg["batch_size"]
    )
    model = TorchAgeModel(feature, w, b).to(device)
    trainable = set_trainable(model, fcfg["unfreeze_blocks"])
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info("Trainable: last %d blocks + head = %.1fM parameters (%d tensors)",
             fcfg["unfreeze_blocks"], n_train / 1e6, len(trainable))  # fmt: skip

    ft_info, history = finetune(model, train_imgs, train_df["age"].to_numpy(np.float32),
                                val_imgs, val_df["age"].to_numpy(np.float32), fcfg, device)  # fmt: skip
    history.to_csv(cfg.artefact("finetune_history"), index=False)
    plot_history(history, ft_info["best_epoch"], cfg.artefact("fig_finetune_curve"))
    trainable_state = {k: v.cpu() for k, v in model.state_dict().items() if k in set(trainable)}
    torch.save(
        {"state_dict": trainable_state, "config": fcfg, **ft_info},
        cfg.artefact("finetune_checkpoint"),
    )

    log.info("Predicting all %d images with the best epoch (%d)", len(df), ft_info["best_epoch"])
    df["pred_age"] = predict_all(model, cfg, df, device, bool(cfg["embeddings"]["flip_tta"]))
    df["pred_source"] = np.where(df["split"] == HEALTHY_TRAIN, "in_sample", "model")
    df = df[df["pred_age"].notna()].reset_index(drop=True)
    df.to_csv(cfg.artefact("age_predictions", tag=TAG), index=False)

    result = {
        "model": "RETFound, last blocks unfrozen (LP-FT)",
        "unfreeze_blocks": fcfg["unfreeze_blocks"],
        "trainable_params_millions": round(n_train / 1e6, 2),
        **lp_info,
        **ft_info,
        "epochs_run": int(history["epoch"].max()),
        "minutes_total": round((time.time() - t_start) / 60, 1),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "note": "healthy_train predictions are in-sample (not out-of-fold) for this model",
        "splits": split_metrics(df),
    }
    result["splits"]["healthy_train_in_sample"] = result["splits"].pop("healthy_train_oof", None)
    cfg.artefact("age_metrics", tag=TAG).write_text(json.dumps(result, indent=2), encoding="utf-8")
    subgroup_metrics(df[df["split"] == HEALTHY_TEST], cfg["splits"]["age_bins"]).to_csv(
        cfg.artefact("test_subgroup_metrics", tag=TAG), index=False
    )
    for name, m in result["splits"].items():
        if m:
            log.info("%-24s n=%5d  MAE %.2f  R² %.3f", name, m["n"], m["mae"], m["r2"])
    return result


if __name__ == "__main__":
    main()
