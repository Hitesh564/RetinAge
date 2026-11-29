"""Single-image retinal age prediction, exactly as in the pipeline.

Same preprocessing as Stage 3 (crop black border, letterbox to 224, ImageNet normalisation), the
frozen RETFound feature with flip averaging, the ridge head folded into torch (Stage 4, checked
equal to the sklearn pipeline), and the bias correction fitted on healthy validation eyes (Stage 5).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import cv2
import numpy as np
import torch

from src.age_model.preprocess import preprocess
from src.age_model.retfound import embed_batch
from src.age_model.torch_age_model import TorchAgeModel, load_torch_age_model
from src.common import Config


@dataclass
class Prediction:
    retinal_age: float  # bias-corrected: age + corrected gap
    raw_predicted_age: float  # what the model says before correction
    corrected_gap: float
    normal_range: tuple[float, float]  # 95 % range of the corrected gap in healthy test eyes
    outside_normal_range: bool
    chronological_age: float

    def to_dict(self) -> dict:
        return asdict(self)


class ImageError(ValueError):
    """The upload is not a usable colour image."""


def decode_image(data: bytes) -> np.ndarray:
    bgr = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ImageError("could not read the file as an image (use JPG or PNG)")
    if min(bgr.shape[:2]) < 128:
        raise ImageError("image is too small (need at least 128 x 128 pixels)")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if float((cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) > 15).mean()) < 0.05:
        raise ImageError("image is almost entirely black")
    return rgb


class Predictor:
    def __init__(self, model: TorchAgeModel, slope: float, intercept: float,
                 normal_range: tuple[float, float], size: int = 224, flip_tta: bool = True):  # fmt: skip
        self.model, self.a, self.b = model.eval(), slope, intercept
        self.normal_range = (float(normal_range[0]), float(normal_range[1]))
        self.size, self.flip_tta = size, flip_tta

    @classmethod
    def from_config(cls, cfg: Config, device: str = "cpu") -> Predictor:
        bias = json.loads(cfg.artefact("bias_correction", mkdir=False).read_text(encoding="utf-8"))
        return cls(load_torch_age_model(cfg, device), bias["slope_a"], bias["intercept_b"],
                   tuple(bias["healthy_test"]["normal_range"]), cfg["embeddings"]["image_size"],
                   cfg["embeddings"].get("flip_tta", True))  # fmt: skip

    @torch.no_grad()
    def raw_age(self, rgb: np.ndarray) -> float:
        x, _ = preprocess(rgb, self.size)
        x = torch.from_numpy(x)[None].to(next(self.model.parameters()).device)
        feat = embed_batch(self.model.feature, x, self.flip_tta)
        return float(self.model.head(feat).squeeze())

    def predict(self, rgb: np.ndarray, age: float) -> Prediction:
        pred = self.raw_age(rgb)
        gap = (pred - age) - (self.a * age + self.b)
        lo, hi = self.normal_range
        return Prediction(round(age + gap, 2), round(pred, 2), round(gap, 2), (round(lo, 2), round(hi, 2)),
                          bool(gap < lo or gap > hi), float(age))  # fmt: skip
