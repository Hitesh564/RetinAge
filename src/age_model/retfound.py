"""Frozen RETFound encoder and its official ``global_pool=True`` feature.

Feature definition (RETFound ``models_vit.py`` with global_pool=True):
mean of the patch tokens taken *before* the encoder's final norm, followed by a LayerNorm without
affine parameters (eps 1e-6). The CLS token is not used.

Usage::

    python -m src.age_model.retfound --download-only   # fetch weights into the HF cache (login node)
"""

from __future__ import annotations

import contextlib
from pathlib import Path

import timm
import torch
import torch.nn.functional as F
from torch import nn

from src.common import Config, get_logger, load_config, stage_parser

log = get_logger("retfound")

ARCH = "vit_large_patch16_224"
ENCODER_PREFIXES = ("blocks.", "patch_embed", "pos_embed", "cls_token")
DROP_PREFIXES = ("decoder", "mask_token", "head", "fc_norm")


def resolve_weights(cfg: Config) -> Path:
    """Local weights_path if set, otherwise download (or reuse the cached copy) from Hugging Face."""
    rcfg = cfg["retfound"]
    if rcfg.get("weights_path"):
        path = cfg.project_path(rcfg["weights_path"])
        if not path.is_file():
            raise FileNotFoundError(f"retfound.weights_path does not exist: {path}")
        return path
    from huggingface_hub import hf_hub_download

    try:
        return Path(hf_hub_download(rcfg["hf_repo_id"], rcfg["hf_filename"]))
    except Exception as exc:  # GatedRepoError, offline without cache, ...
        raise RuntimeError(
            f"Could not get {rcfg['hf_filename']} from {rcfg['hf_repo_id']}: {exc}\n"
            "Request access on the model page, then run `huggingface-cli login` on this machine "
            "(on a cluster: download once on the login node with "
            "`python -m src.age_model.retfound --download-only`)."
        ) from exc


def load_state_dict(path: str | Path) -> dict[str, torch.Tensor]:
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        # The official checkpoint also pickles its training args; it comes from the pinned HF repo.
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    sd = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
    sd = {k.removeprefix("module."): v for k, v in sd.items()}
    return {k: v for k, v in sd.items() if not k.startswith(DROP_PREFIXES)}


def build_encoder(state_dict: dict[str, torch.Tensor] | None, arch: str = ARCH) -> nn.Module:
    """timm ViT with RETFound weights; raises if any encoder key is missing."""
    model = timm.create_model(arch, pretrained=False, num_classes=0)
    if state_dict is not None:
        result = model.load_state_dict(state_dict, strict=False)
        missing = [k for k in result.missing_keys if k.startswith(ENCODER_PREFIXES)]
        if missing:
            raise RuntimeError(f"RETFound checkpoint is missing encoder keys: {missing[:10]}")
        log.info(
            "RETFound loaded (%d tensors; ignored missing %s; unexpected %s)",
            len(state_dict),
            result.missing_keys or "none",
            result.unexpected_keys or "none",
        )
    model.norm = nn.Identity()  # the feature is taken BEFORE the final norm
    return model


class RetfoundFeature(nn.Module):
    """image batch (B, 3, H, W) -> RETFound global-pool feature (B, embed_dim)."""

    def __init__(self, encoder: nn.Module):
        super().__init__()
        if not isinstance(encoder.norm, nn.Identity):
            raise ValueError("encoder.norm must be nn.Identity (feature is pre-norm)")
        self.encoder = encoder
        self.embed_dim = int(encoder.embed_dim)
        self.n_prefix = int(getattr(encoder, "num_prefix_tokens", 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tok = self.encoder.forward_features(x)  # (B, prefix + patches, D)
        pooled = tok[:, self.n_prefix :, :].mean(dim=1)
        return F.layer_norm(pooled.float(), (self.embed_dim,), eps=1e-6)


@torch.no_grad()
def embed_batch(model: RetfoundFeature, x: torch.Tensor, flip_tta: bool) -> torch.Tensor:
    """Feature, optionally averaged with the feature of the horizontally flipped image."""
    amp = (
        torch.autocast(device_type="cuda", dtype=torch.float16)
        if x.device.type == "cuda"
        else contextlib.nullcontext()
    )
    with amp:
        feat = model(x)
        if flip_tta:
            feat = 0.5 * (feat + model(torch.flip(x, dims=[3])))
    return feat.float()


def load_retfound_feature(cfg: Config, device: str | torch.device = "cpu") -> RetfoundFeature:
    weights = resolve_weights(cfg)
    model = RetfoundFeature(build_encoder(load_state_dict(weights)))
    model.eval().requires_grad_(False)
    return model.to(device)


def main(argv: list[str] | None = None) -> None:
    parser = stage_parser(__doc__)
    parser.add_argument("--download-only", action="store_true", help="only fetch the weights")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    path = resolve_weights(cfg)
    log.info("Weights at %s (%.2f GB)", path, path.stat().st_size / 1e9)
    if not args.download_only:
        load_retfound_feature(cfg)


if __name__ == "__main__":
    main()
