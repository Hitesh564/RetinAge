"""Fundus preprocessing shared by Stage 3 (embeddings) and Stage 10 (occlusion).

crop black border -> letterbox to a square -> /255 -> ImageNet mean/std. No CLAHE.

The geometry of the crop + letterbox is returned as a :class:`Geometry` so Stage 10 can apply the
*identical* transform to AutoMorph masks (nearest-neighbour), keeping heatmaps and masks aligned.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
BORDER_THRESHOLD = 10  # gray level; rows/cols with any pixel above this are kept


@dataclass(frozen=True)
class Geometry:
    """Crop box (y0, y1, x0, x1) in the original image, then resize + pad to size x size."""

    y0: int
    y1: int
    x0: int
    x1: int
    new_h: int
    new_w: int
    pad_y: int
    pad_x: int
    size: int


def load_rgb(path: str | Path) -> np.ndarray | None:
    """Read an image as RGB uint8; None if unreadable. Works with spaces/unicode in Windows paths."""
    buf = np.fromfile(str(path), dtype=np.uint8) if Path(path).is_file() else None
    if buf is None or buf.size == 0:
        return None
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def compute_geometry(img_rgb: np.ndarray, size: int, threshold: int = BORDER_THRESHOLD) -> Geometry:
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    mask = gray > threshold
    rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    if rows.size == 0 or cols.size == 0:  # fully black image: keep everything
        y0, y1, x0, x1 = 0, img_rgb.shape[0], 0, img_rgb.shape[1]
    else:
        y0, y1, x0, x1 = int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1
    h, w = y1 - y0, x1 - x0
    scale = size / max(h, w)
    new_h, new_w = max(1, round(h * scale)), max(1, round(w * scale))
    return Geometry(y0, y1, x0, x1, new_h, new_w, (size - new_h) // 2, (size - new_w) // 2, size)


def apply_geometry(img: np.ndarray, g: Geometry, nearest: bool = False) -> np.ndarray:
    """Crop + letterbox `img` (H x W or H x W x C) with geometry `g`. Use nearest=True for masks."""
    crop = img[g.y0 : g.y1, g.x0 : g.x1]
    if nearest:
        interp = cv2.INTER_NEAREST
    else:
        interp = cv2.INTER_AREA if g.new_h < crop.shape[0] else cv2.INTER_LINEAR
    resized = cv2.resize(crop, (g.new_w, g.new_h), interpolation=interp)
    out = np.zeros((g.size, g.size, *img.shape[2:]), dtype=img.dtype)
    out[g.pad_y : g.pad_y + g.new_h, g.pad_x : g.pad_x + g.new_w] = resized
    return out


def normalise(img_rgb_uint8: np.ndarray) -> np.ndarray:
    """uint8 H x W x 3 -> float32 3 x H x W, ImageNet-normalised."""
    x = img_rgb_uint8.astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(x.transpose(2, 0, 1))


def preprocess(img_rgb: np.ndarray, size: int = 224) -> tuple[np.ndarray, Geometry]:
    """Full Stage 3 preprocessing. Returns (3 x size x size float32, geometry)."""
    g = compute_geometry(img_rgb, size)
    return normalise(apply_geometry(img_rgb, g)), g
