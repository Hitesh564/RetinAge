"""Image -> predicted age as one ``torch.nn.Module`` (needed for occlusion in Stage 10).

RETFound feature + StandardScaler + Ridge are folded into one linear layer::

    w = coef / scale
    b = intercept - (mean / scale) @ coef
    age(x) = feat(x) @ w + b

No flip TTA inside this model (occlusion perturbs one orientation). The ``--check`` mode verifies
that the folded model equals ``pipeline.predict(feat)`` within 1e-3 on real images.

Usage::

    python -m src.age_model.torch_age_model --config configs/config.yaml --check
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.pipeline import Pipeline
from torch import nn

from src.age_model.preprocess import load_rgb, preprocess
from src.age_model.retfound import RetfoundFeature, load_retfound_feature
from src.common import HEALTHY_TEST, Config, get_logger, load_config, stage_parser, start_run_log

log = get_logger("stage4.torch_age_model")


def fold_pipeline(pipe: Pipeline) -> tuple[np.ndarray, float]:
    scaler, ridge = pipe.named_steps["standardscaler"], pipe.named_steps["ridge"]
    coef = np.asarray(ridge.coef_, dtype=np.float64).ravel()
    scale = np.asarray(scaler.scale_, dtype=np.float64)
    mean = np.asarray(scaler.mean_, dtype=np.float64)
    w = coef / scale
    b = float(ridge.intercept_) - float((mean / scale) @ coef)
    return w, b


class TorchAgeModel(nn.Module):
    """(B, 3, H, W) normalised images -> (B,) predicted age in years."""

    def __init__(self, feature: RetfoundFeature, w: np.ndarray, b: float):
        super().__init__()
        self.feature = feature
        self.head = nn.Linear(len(w), 1)
        with torch.no_grad():
            self.head.weight.copy_(torch.as_tensor(w, dtype=torch.float32)[None, :])
            self.head.bias.fill_(b)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.feature(x).float()).squeeze(-1)


def build_torch_age_model(feature: RetfoundFeature, pipe: Pipeline) -> TorchAgeModel:
    w, b = fold_pipeline(pipe)
    return TorchAgeModel(feature, w, b).eval().requires_grad_(False)


def load_torch_age_model(cfg: Config, device: str | torch.device = "cpu") -> TorchAgeModel:
    pipe = joblib.load(cfg.artefact("ridge_model", mkdir=False))
    return build_torch_age_model(load_retfound_feature(cfg, device), pipe).to(device)


@torch.no_grad()
def check_equivalence(
    model: TorchAgeModel, pipe: Pipeline, x: torch.Tensor, tol: float = 1e-3
) -> float:
    folded = model(x).cpu().numpy().astype(np.float64)
    feats = model.feature(x).cpu().numpy().astype(np.float64)
    reference = pipe.predict(feats)
    max_diff = float(np.max(np.abs(folded - reference)))
    if max_diff > tol:
        raise AssertionError(
            f"Folded model differs from pipeline.predict by {max_diff:.2e} > {tol}"
        )
    return max_diff


def main(argv: list[str] | None = None) -> None:
    parser = stage_parser(__doc__)
    parser.add_argument("--check", action="store_true", help="verify on 10 healthy_test images")
    parser.add_argument("--n", type=int, default=10)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    start_run_log(cfg, __file__)
    if not args.check:
        parser.error("nothing to do; pass --check")

    pipe = joblib.load(cfg.artefact("ridge_model", mkdir=False))
    model = build_torch_age_model(load_retfound_feature(cfg, "cpu"), pipe)
    table = pd.read_csv(cfg.artefact("master_table", mkdir=False), dtype={"image_id": str})
    rows = table[table["split"] == HEALTHY_TEST].sample(args.n, random_state=cfg["splits"]["seed"])
    size = int(cfg["embeddings"]["image_size"])
    x = torch.from_numpy(
        np.stack([preprocess(load_rgb(cfg.data_path(p)), size)[0] for p in rows["image_path"]])
    )
    max_diff = check_equivalence(model, pipe, x)
    log.info(
        "Folded model == pipeline.predict on %d images (max |diff| %.2e years)", len(rows), max_diff
    )


if __name__ == "__main__":
    main()
