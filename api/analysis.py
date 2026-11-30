"""Step-by-step analysis of ONE uploaded fundus photo, for the website's live walkthrough.

Every step reuses the pipeline's own code, so what the website shows is what the pipeline does:

  Branch A (seconds)                       Branch B (minutes on a laptop CPU)
  1 input      quality check               6 automorph   AutoMorph M0 crop / standardise
  2 preprocess crop + letterbox 224 px     7 occlusion   occlusion map on the M0 image (Stage 10)
  3 encode     frozen RETFound, 1,024-d    8 vessels     M2 vessel segmentation
  4 estimate   ridge head -> raw age       9 artery_vein M2 artery / vein classification
  5 correct    bias correction -> gap     10 disc        M2 optic disc / cup
                                          11 biomarkers  M3 measurements -> normative z-scores
                                          12 explain     linear contributions + region enrichment
                                          13 report      one-page summary

A job runs in a background thread; the API returns the steps as they finish (polling). The photo
lives in memory and, for AutoMorph (which works on files), in a temporary folder that is deleted
when the job ends. Nothing is logged. Research prototype, not a diagnosis.
"""

from __future__ import annotations

import base64
import shutil
import tempfile
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import torch

from api.predictor import Predictor
from src.age_model.preprocess import apply_geometry, compute_geometry, load_rgb, normalise
from src.age_model.retfound import embed_batch
from src.common import Config
from src.explain.occlusion import load_masks, occlusion_map
from src.explain.region_enrichment import enrichment
from src.vessels import run_automorph_local as ral
from src.vessels.import_automorph import BIOMARKERS, CORE, clean, read_run
from src.vessels.normative_z import score

STEPS = [
    ("input", "Upload & quality check", "A"),
    ("preprocess", "Crop & resize for RETFound", "A"),
    ("encode", "RETFound encoding", "A"),
    ("estimate", "Ridge head: raw age", "A"),
    ("correct", "Bias correction: the gap", "A"),
    ("automorph", "AutoMorph crop & standardise", "B"),
    ("occlusion", "Occlusion map: where the model looks", "B"),
    ("vessels", "Vessel segmentation", "B"),
    ("artery_vein", "Arteries vs veins", "B"),
    ("disc", "Optic disc & cup", "B"),
    ("biomarkers", "Vessel biomarkers vs healthy eyes", "B"),
    ("explain", "What goes with this eye's gap", "B"),
    ("report", "Report card", "B"),
]
# AutoMorph steps (run_automorph_local.STEPS names) behind each website step
AUTOMORPH_STEPS = {
    "automorph": ("resolution", "data_dirs", "M0_preprocess", "M1_skip"),
    "vessels": ("M2_vessel",),
    "artery_vein": ("M2_artery_vein",),
    "disc": ("M2_disc_cup",),
    "biomarkers": ("M2_disc_centre", "M3_macular_whole", "M3_macular_zone_b", "merge_macular"),
}
CAMERAS = {"canon": "Canon CR", "nikon": "NIKON NF5050", "other": "odir_mixed"}
DEMO_OCCLUSION = {"window": 32, "stride": 32, "blur_kernel": 31}  # 7 x 7 grid (pipeline: stride 16)
NAME = "eye"  # AutoMorph file stem (no dots allowed)
JOB_TTL = 30 * 60
DISCLAIMER = (
    "Research prototype, not a diagnosis. Biomarkers are associated with the gap, not causes of it."
)

# site palette (RGB)
EMBER, AMBER, ICE, BLOOD = (255, 90, 31), (255, 181, 71), (110, 227, 255), (200, 30, 40)


# --------------------------------------------------------------------------- image helpers


def _fit(img: np.ndarray, side: int) -> np.ndarray:
    h, w = img.shape[:2]
    s = side / max(h, w)
    if s >= 1:
        return img
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def _url(rgb: np.ndarray, side: int = 560, png: bool = False) -> str:
    img = _fit(rgb, side)
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if img.ndim == 3 else img
    ok, buf = cv2.imencode(
        ".png" if png else ".jpg", bgr, [] if png else [cv2.IMWRITE_JPEG_QUALITY, 86]
    )
    if not ok:
        raise RuntimeError("could not encode image")
    return f"data:image/{'png' if png else 'jpeg'};base64,{base64.b64encode(buf).decode()}"


def _up(img: np.ndarray, k: int) -> np.ndarray:
    return cv2.resize(img, (img.shape[1] * k, img.shape[0] * k), interpolation=cv2.INTER_NEAREST)


def _ramp(v: np.ndarray, stops: list[tuple[float, tuple[int, int, int]]]) -> np.ndarray:
    """Map values in [0, 1] through colour stops -> uint8 RGB."""
    v = np.clip(v, 0, 1)
    xs = [s[0] for s in stops]
    out = np.stack([np.interp(v, xs, [s[1][c] for s in stops]) for c in range(3)], axis=-1)
    return out.astype(np.uint8)


SEQ = [(0, (8, 8, 14)), (0.35, (90, 20, 40)), (0.65, EMBER), (0.85, AMBER), (1, (255, 246, 220))]
DIV = [(0, ICE), (0.5, (14, 14, 20)), (1, EMBER)]


def _overlay(
    base: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], alpha: float
) -> np.ndarray:
    out = base.astype(np.float32)
    out[mask] = out[mask] * (1 - alpha) + np.array(color, np.float32) * alpha
    return out.astype(np.uint8)


def _contour(
    base: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], thick: int
) -> np.ndarray:
    out = base.copy()
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, cs, -1, color, thick, lineType=cv2.LINE_AA)
    return out


def _grey(rgb: np.ndarray, k: float = 0.6) -> np.ndarray:
    """Darkened greyscale copy, so coloured heat stays visible on an orange retina."""
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return (np.repeat(g[..., None], 3, axis=2) * k).astype(np.uint8)


def _largest(mask: np.ndarray, inside: np.ndarray | None = None) -> np.ndarray:
    """Largest connected blob; with ``inside``, only blobs whose centre lies in that mask count."""
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    best, area = 0, 0
    for i in range(1, n):
        cx, cy = int(cent[i][0]), int(cent[i][1])
        if inside is not None and not inside[cy, cx]:
            continue
        if stats[i, cv2.CC_STAT_AREA] > area:
            best, area = i, stats[i, cv2.CC_STAT_AREA]
    return lab == best if best else np.zeros(mask.shape, bool)


def _r(x: float | None, k: int = 2) -> float | None:
    return None if x is None or not np.isfinite(x) else round(float(x), k)


# --------------------------------------------------------------------------- jobs


@dataclass
class Job:
    id: str
    created: float
    steps: list[dict]
    status: str = "queued"  # queued | running | done | error
    error: str | None = None
    finished: float | None = None
    started: float | None = None
    ctx: dict = field(default_factory=dict)

    def public(self, queue: int) -> dict:
        return {"id": self.id, "status": self.status, "error": self.error, "queue_position": queue,
                "elapsed": round((self.finished or time.time()) - (self.started or time.time()), 1),
                "steps": self.steps, "disclaimer": DISCLAIMER}  # fmt: skip


class Analyzer:
    """Owns the loaded models and a single worker thread (one analysis at a time on a laptop)."""

    def __init__(self, cfg: Config | None, predictor: Predictor, automorph: bool | None = None,
                 normative: dict | None = None, coefs: pd.DataFrame | None = None):  # fmt: skip
        self.p, self.model, self.size = predictor, predictor.model, predictor.size
        if normative is None:
            normative = joblib.load(cfg.artefact("normative_models", mkdir=False))["models"]
        if coefs is None:
            c = pd.read_csv(cfg.artefact("gap_linear_coefficients", mkdir=False))
            coefs = c[c.feature_set == "core"].set_index("biomarker")
        self.normative, self.coefs = normative, coefs
        self.automorph = (
            (ral.VENV_PY.exists() and ral.REPO.exists()) if automorph is None else automorph
        )
        self.single_model = bool(cfg["automorph"].get("single_model", True)) if cfg else True
        self.jobs: dict[str, Job] = {}
        self.queue: list[str] = []
        self.lock = threading.Lock()
        self.wake = threading.Event()
        threading.Thread(target=self._worker, daemon=True, name="analysis").start()

    # ---- public API
    def submit(self, rgb: np.ndarray, age: float, sex: str, camera: str) -> Job:
        steps = [{"key": k, "title": t, "phase": ph, "status": "pending", "seconds": None,
                  "images": {}, "data": {}} for k, t, ph in STEPS]  # fmt: skip
        if not self.automorph:
            for s in steps:
                if s["phase"] == "B":
                    s.update(
                        status="skipped",
                        data={"reason": "AutoMorph is not installed on this server"},
                    )
        job = Job(uuid.uuid4().hex[:12], time.time(), steps,
                  ctx={"rgb": rgb, "age": float(age), "sex": sex, "camera": CAMERAS.get(camera, "odir_mixed")})  # fmt: skip
        with self.lock:
            self._purge()
            self.jobs[job.id] = job
            self.queue.append(job.id)
        self.wake.set()
        return job

    def get(self, job_id: str) -> dict | None:
        with self.lock:
            job = self.jobs.get(job_id)
            if job is None:
                return None
            q = self.queue.index(job_id) if job_id in self.queue else 0
            return job.public(q)

    # ---- worker
    def _purge(self) -> None:
        now = time.time()
        for k in [k for k, j in self.jobs.items() if j.finished and now - j.finished > JOB_TTL]:
            del self.jobs[k]

    def _worker(self) -> None:
        while True:
            self.wake.wait()
            with self.lock:
                job_id = self.queue[0] if self.queue else None
                if job_id is None:
                    self.wake.clear()
                    continue
                job = self.jobs[job_id]
            self.run(job)
            with self.lock:
                self.queue.pop(0)

    def run(self, job: Job) -> None:
        job.status, job.started = "running", time.time()
        tmp = Path(tempfile.mkdtemp(prefix="retinage_"))
        try:
            ctx = job.ctx
            for key, fn in (("input", self.s_input), ("preprocess", self.s_preprocess), ("encode", self.s_encode),
                            ("estimate", self.s_estimate), ("correct", self.s_correct)):  # fmt: skip
                self._step(job, key, fn, ctx)
            if self.automorph:
                ctx["run"] = tmp
                (tmp / "images").mkdir()
                cv2.imwrite(
                    str(tmp / "images" / f"{NAME}.png"), cv2.cvtColor(ctx["rgb"], cv2.COLOR_RGB2BGR)
                )
                for key, fn in (("automorph", self.s_automorph), ("occlusion", self.s_occlusion),
                                ("vessels", self.s_vessels), ("artery_vein", self.s_artery_vein),
                                ("disc", self.s_disc), ("biomarkers", self.s_biomarkers),
                                ("explain", self.s_explain)):  # fmt: skip
                    try:
                        self._step(job, key, fn, ctx)
                    except Exception as e:  # noqa: BLE001  later Branch B steps cannot run; Branch A stands
                        rest = [
                            s for s in job.steps if s["phase"] == "B" and s["status"] == "pending"
                        ]
                        for s in rest:
                            s.update(
                                status="skipped", data={"reason": f"needs '{key}', which failed"}
                            )
                        job.error = f"{key}: {e}"
                        break
            self._step(job, "report", self.s_report, ctx)
            job.status = "done"
        except Exception as e:  # noqa: BLE001
            job.status, job.error = "error", f"{type(e).__name__}: {e}"
            traceback.print_exc()
        finally:
            job.finished = time.time()
            job.ctx = {}  # drop the photo and intermediate arrays
            shutil.rmtree(tmp, ignore_errors=True)

    def _step(self, job: Job, key: str, fn, ctx: dict) -> None:
        s = next(x for x in job.steps if x["key"] == key)
        s["status"] = "running"
        t0 = time.time()
        try:
            images, data = fn(ctx)
        except Exception as e:
            s.update(
                status="error", seconds=round(time.time() - t0, 1), data={"reason": str(e)[:300]}
            )
            raise
        s.update(status="done", seconds=round(time.time() - t0, 1), images=images, data=data)

    def _automorph(self, ctx: dict, key: str) -> None:
        steps = {n: (cwd, args) for n, cwd, args in ral.STEPS}
        for name in AUTOMORPH_STEPS[key]:
            cwd, args = steps[name]
            ral.run_step(ctx["run"], name, cwd, args, "cpu", self.single_model)

    # ---- Branch A
    def s_input(self, ctx):
        rgb = ctx["rgb"]
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        retina = gray > 15
        h, w = gray.shape
        field_frac = float(retina.mean())
        bright = float(gray[retina].mean()) if retina.any() else 0.0
        small = _fit(rgb[:, :, 1], 768)
        sharp = float(
            cv2.Laplacian(small, cv2.CV_64F)[_fit(retina.astype(np.uint8), 768) > 0].var()
        )
        checks = [
            {"name": "Resolution", "value": f"{w} x {h} px", "ok": min(h, w) >= 512},
            {
                "name": "Retina in frame",
                "value": f"{100 * field_frac:.0f}% of the photo",
                "ok": field_frac >= 0.3,
            },
            {
                "name": "Exposure",
                "value": f"mean brightness {bright:.0f} / 255",
                "ok": 35 <= bright <= 210,
            },
            {
                "name": "Detail (focus)",
                "value": f"Laplacian variance {sharp:.0f}",
                "ok": sharp >= 8,
            },
        ]
        return {"photo": _url(rgb, 640)}, {"checks": checks, "usable": all(c["ok"] for c in checks)}

    def s_preprocess(self, ctx):
        g = compute_geometry(ctx["rgb"], self.size)
        small = apply_geometry(ctx["rgb"], g)
        ctx["x"] = torch.from_numpy(normalise(small))[None]
        big = _up(small, 2)
        grid = big.copy()
        step = 2 * 16
        for i in range(0, big.shape[0] + 1, step):
            grid[max(0, i - 1) : i + 1, :] = (
                grid[max(0, i - 1) : i + 1, :] * 0.4 + np.array(AMBER) * 0.6
            ).astype(np.uint8)
            grid[:, max(0, i - 1) : i + 1] = (
                grid[:, max(0, i - 1) : i + 1] * 0.4 + np.array(AMBER) * 0.6
            ).astype(np.uint8)
        data = {"crop": [g.x0, g.y0, g.x1 - g.x0, g.y1 - g.y0], "size": self.size, "patch": 16,
                "patches": (self.size // 16) ** 2}  # fmt: skip
        return {"input": _url(big, 448), "patches": _url(grid, 448)}, data

    def s_encode(self, ctx):
        with torch.no_grad():
            feat = embed_batch(self.model.feature, ctx["x"], self.p.flip_tta)[0].cpu().numpy()
        ctx["feat"] = feat
        side = int(np.ceil(np.sqrt(len(feat))))
        tile = np.zeros(side * side, np.float32)
        tile[: len(feat)] = (np.clip(feat, -3, 3) + 3) / 6
        img = _up(_ramp(tile.reshape(side, side), SEQ), 10)
        data = {"dims": len(feat), "flip_tta": self.p.flip_tta, "mean": _r(feat.mean(), 3), "sd": _r(feat.std(), 3),
                "model": "RETFound ViT-Large, frozen (self-supervised on 1.6 M retinal images)"}  # fmt: skip
        return {"features": _url(img, 320, png=True)}, data

    def s_estimate(self, ctx):
        w = self.model.head.weight.detach().cpu().numpy()[0]
        b = float(self.model.head.bias.detach().cpu().numpy()[0])
        contrib = w * ctx["feat"]
        raw = float(contrib.sum() + b)
        ctx["raw"] = raw
        side = int(np.ceil(np.sqrt(len(contrib))))
        lim = float(np.percentile(np.abs(contrib), 99)) or 1.0
        tile = np.full(side * side, 0.5, np.float32)
        tile[: len(contrib)] = 0.5 + 0.5 * np.clip(contrib / lim, -1, 1)
        img = _up(_ramp(tile.reshape(side, side), DIV), 10)
        order = np.argsort(contrib)
        data = {"raw_age": _r(raw, 1), "intercept": _r(b, 1), "sum_features": _r(contrib.sum(), 1),
                "older": [{"dim": int(i), "years": _r(contrib[i], 2)} for i in order[::-1][:5]],
                "younger": [{"dim": int(i), "years": _r(contrib[i], 2)} for i in order[:5]]}  # fmt: skip
        return {"contributions": _url(img, 320, png=True)}, data

    def s_correct(self, ctx):
        age, raw = ctx["age"], ctx["raw"]
        expected = self.p.a * age + self.p.b
        gap = (raw - age) - expected
        lo, hi = self.p.normal_range
        ctx["gap"] = gap
        data = {"age": age, "raw_age": _r(raw, 1), "raw_gap": _r(raw - age, 1), "expected_bias": _r(expected, 1),
                "slope": _r(self.p.a, 3), "intercept": _r(self.p.b, 2), "corrected_gap": _r(gap, 1),
                "retinal_age": _r(age + gap, 1), "normal_range": [_r(lo, 1), _r(hi, 1)],
                "outside": bool(gap < lo or gap > hi)}  # fmt: skip
        return {}, data

    # ---- Branch B
    def s_automorph(self, ctx):
        self._automorph(ctx, "automorph")
        m0 = load_rgb(ctx["run"] / "Results" / "M0" / "images" / f"{NAME}.png")
        if m0 is None:
            raise RuntimeError("AutoMorph could not find a circular retina in this photo")
        ctx["m0"] = m0
        return {"m0": _url(m0, 560)}, {"size": list(m0.shape[:2])}

    def s_occlusion(self, ctx):
        g = compute_geometry(ctx["m0"], self.size)
        small = apply_geometry(ctx["m0"], g)
        ctx["g"], ctx["small"] = g, small
        x = torch.from_numpy(normalise(small))[None]
        with torch.no_grad():
            pred = float(self.model(x))
        heat = occlusion_map(self.model, x, DEMO_OCCLUSION)
        ctx["heat"] = heat
        lim = float(np.abs(heat).max()) or 1.0
        hm = _ramp(0.5 + 0.5 * heat / lim, DIV)
        # display only: smooth the coarse grid and keep it on the retina (numbers use the raw map)
        retina = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY) > 10
        soft = cv2.GaussianBlur(heat, (0, 0), DEMO_OCCLUSION["stride"] / 2) * retina
        ctx["soft"] = soft
        slim = float(np.abs(soft).max()) or 1.0
        over = _grey(small).astype(np.float32)
        a = np.clip(np.abs(soft) / slim, 0, 1)[..., None] * 0.8
        col = np.where(soft[..., None] > 0, np.array(EMBER, np.float32), np.array(ICE, np.float32))
        over = (over * (1 - a) + col * a).astype(np.uint8)
        n = (self.size - DEMO_OCCLUSION["window"]) // DEMO_OCCLUSION["stride"] + 1
        data = {"grid": f"{n} x {n}", "window": DEMO_OCCLUSION["window"], "stride": DEMO_OCCLUSION["stride"],
                "max_years": _r(lim, 2), "pred_on_m0": _r(pred, 1)}  # fmt: skip
        return {"heat": _url(_up(hm, 2), 448, png=True), "overlay": _url(_up(over, 2), 448)}, data

    def _masks(self, ctx) -> dict[str, np.ndarray]:
        return load_masks(ctx["run"], NAME, ctx["m0"].shape[:2])

    def s_vessels(self, ctx):
        self._automorph(ctx, "vessels")
        m = self._masks(ctx)["vessel"]
        if not m.any():
            raise RuntimeError("no vessels were segmented")
        retina = cv2.cvtColor(ctx["m0"], cv2.COLOR_RGB2GRAY) > 10
        mask_img = np.zeros((*m.shape, 3), np.uint8)
        mask_img[m] = (240, 240, 245)
        over = _overlay((ctx["m0"] * 0.55).astype(np.uint8), m, EMBER, 0.9)
        return {"mask": _url(mask_img, 560, png=True), "overlay": _url(over, 560)}, {
            "vessel_pct": _r(100 * m.sum() / max(1, retina.sum()), 1)
        }

    def s_artery_vein(self, ctx):
        self._automorph(ctx, "artery_vein")
        m = self._masks(ctx)
        av = np.zeros((*m["artery"].shape, 3), np.uint8)
        av[m["vein"]] = ICE
        av[m["artery"]] = EMBER
        retina = cv2.cvtColor(ctx["m0"], cv2.COLOR_RGB2GRAY) > 10
        n = max(1, retina.sum())
        return {"av": _url(av, 560, png=True)}, {"artery_pct": _r(100 * m["artery"].sum() / n, 1),
                                                 "vein_pct": _r(100 * m["vein"].sum() / n, 1)}  # fmt: skip

    def s_disc(self, ctx):
        self._automorph(ctx, "disc")
        p = ctx["run"] / "Results" / "M2" / "optic_disc_cup" / "raw" / f"{NAME}.png"
        dc = cv2.imread(str(p), cv2.IMREAD_COLOR)
        img = ctx["m0"].copy()
        found = False
        if dc is not None:
            dc = cv2.resize(dc, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)[
                :, :, ::-1
            ]
            # AutoMorph: disc red, cup blue (RGB). Keep the largest blob away from the field edge
            # (AutoMorph sometimes marks a crescent at the rim of the photo as "disc").
            retina = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) > 10
            k = max(3, img.shape[0] // 12)
            core = cv2.erode(retina.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
            disc = _largest(dc.max(axis=2) > 0, core)
            cup = _largest((dc[..., 2] > 127) & disc)
            found = bool(disc.sum() > 50)
            t = max(2, img.shape[0] // 300)
            img = _contour(_contour(img, disc, AMBER, t), cup, ICE, t)
        return {"disc": _url(img, 560)}, {"found": found}

    def s_biomarkers(self, ctx):
        self._automorph(ctx, "biomarkers")
        raw = read_run(ctx["run"])
        if raw is None or raw.empty:
            raise RuntimeError("AutoMorph produced no measurements for this photo")
        row = clean(raw).iloc[[0]].assign(age=ctx["age"], sex=ctx["sex"], camera=ctx["camera"])
        coefs = self.coefs
        out = []
        for b in BIOMARKERS:
            v = row[b].iloc[0]
            z = (
                float(score(row, self.normative[b]).iloc[0])
                if b in self.normative and pd.notna(v)
                else None
            )
            label = coefs.loc[f"z_{b}", "label"] if f"z_{b}" in coefs.index else b.replace("_", " ")
            out.append({"biomarker": b, "label": label, "value": _r(v, 4), "z": _r(z, 2),
                        "flag": z is not None and abs(z) > 2, "core": b in CORE})  # fmt: skip
        ctx["bio"] = out
        return {}, {
            "rows": out,
            "disc_found": bool(row["disc_found"].iloc[0]),
            "camera": ctx["camera"],
        }

    def s_explain(self, ctx):
        contrib = []
        for r in ctx["bio"]:
            key = f"z_{r['biomarker']}"
            if r["core"] and r["z"] is not None and key in self.coefs.index:
                c = self.coefs.loc[key]
                contrib.append({"label": r["label"], "z": r["z"], "coef": _r(c["coef_years_per_sd"], 2),
                                "years": _r(c["coef_years_per_sd"] * r["z"], 2), "significant": bool(c["p_bh"] < 0.05)})  # fmt: skip
        contrib.sort(key=lambda d: -abs(d["years"]))
        masks = {
            k: apply_geometry(m.astype(np.uint8), ctx["g"], nearest=True) > 0
            for k, m in self._masks(ctx).items()
        }
        retina = cv2.cvtColor(ctx["small"], cv2.COLOR_RGB2GRAY) > 10
        masks["retina"] = retina
        masks["background"] = retina & ~masks["vessel"] & ~masks["disc"]
        enr = enrichment(ctx["heat"], masks)
        regions = [
            {"region": k, "enrichment": _r(enr.get(k), 2)}
            for k in ("vessel", "artery", "vein", "disc", "background")
        ]
        heat = ctx["soft"]
        lim = float(np.clip(heat, 0, None).max()) or 1.0
        a = (np.clip(heat, 0, None) / lim)[..., None] * 0.7
        over = (_grey(ctx["small"]) * (1 - a) + np.array(EMBER, np.float32) * a).astype(np.uint8)
        over = _contour(_up(over, 2), _up(masks["vessel"].astype(np.uint8), 2) > 0, ICE, 1)
        return {"overlay": _url(over, 448)}, {"contributions": contrib, "sum_years": _r(sum(c["years"] for c in contrib), 1),
                                              "regions": regions}  # fmt: skip

    def s_report(self, ctx):
        # built from what the earlier steps stored; the website renders the summary
        return {}, {"disclaimer": DISCLAIMER}
