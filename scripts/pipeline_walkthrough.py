"""Save the website's step-by-step walkthrough for one eye as image files (offline / viva backup).

Runs exactly what the website's live demo runs (api/analysis.py) and writes, per eye, to
``outputs/walkthrough/<image_id>/``: one PNG per step image, ``steps.json`` (numbers) and
``contact_sheet.png`` (all steps on one page).

The folder is git-ignored: these are patient photographs (BRSET licence: never commit or share).

Usage::

    .venv/Scripts/python.exe scripts/pipeline_walkthrough.py --image-id img01915
    .venv/Scripts/python.exe scripts/pipeline_walkthrough.py --file my_photo.jpg --age 60 --sex M
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from api.analysis import Analyzer  # noqa: E402
from api.predictor import Predictor  # noqa: E402
from src.age_model.preprocess import load_rgb  # noqa: E402
from src.common import load_config  # noqa: E402


def decode(url: str) -> np.ndarray:
    buf = np.frombuffer(base64.b64decode(url.split(",", 1)[1]), np.uint8)
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument(
        "--image-id", help="an image in the master table (age / sex / camera taken from it)"
    )
    ap.add_argument("--file", help="any fundus photo (then give --age, --sex, --camera)")
    ap.add_argument("--age", type=float)
    ap.add_argument("--sex", default="F", choices=["F", "M"])
    ap.add_argument("--camera", default="other", choices=["canon", "nikon", "other"])
    args = ap.parse_args()
    cfg = load_config(args.config)

    if args.image_id:
        t = pd.read_csv(
            cfg.artefact("master_table", mkdir=False), dtype={"image_id": str}
        ).set_index("image_id")
        r = t.loc[args.image_id]
        rgb, age, name = load_rgb(cfg.data_path(r.image_path)), float(r.age), args.image_id
        sex = r.sex if r.sex in ("F", "M") else args.sex
        cam = {"Canon CR": "canon", "NIKON NF5050": "nikon"}.get(str(r.get("camera")), "other")
    elif args.file and args.age:
        rgb, age, name, sex, cam = (
            load_rgb(args.file),
            args.age,
            Path(args.file).stem,
            args.sex,
            args.camera,
        )
    else:
        ap.error("give --image-id, or --file with --age")
    if rgb is None:
        raise SystemExit("could not read the image")

    analyzer = Analyzer(cfg, Predictor.from_config(cfg))
    job = analyzer.submit(rgb, age, sex, cam)
    while (j := analyzer.get(job.id))["status"] not in ("done", "error"):
        time.sleep(1)
    out = cfg.output_root / "walkthrough" / name
    out.mkdir(parents=True, exist_ok=True)

    tiles = []
    for i, s in enumerate(j["steps"], 1):
        for k, url in s["images"].items():
            img = decode(url)
            cv2.imwrite(
                str(out / f"{i:02d}_{s['key']}_{k}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            )
            tiles.append((f"{i:02d} {s['title']} ({k})", img))
        print(f"{i:02d} {s['key']:12s} {s['status']:8s} {s['seconds'] or 0:6.1f} s")
    (out / "steps.json").write_text(
        json.dumps([{k: v for k, v in s.items() if k != "images"} for s in j["steps"]], indent=2)
    )

    import matplotlib.pyplot as plt

    cols = 4
    rows = -(-len(tiles) // cols)
    fig, axes = plt.subplots(
        rows, cols, figsize=(4 * cols, 4.2 * rows), squeeze=False, facecolor="#05060a"
    )
    for ax, (title, img) in zip(axes.flat, tiles, strict=False):
        ax.imshow(img, interpolation="nearest")
        ax.set_title(title, color="#f3efe8", fontsize=9, loc="left")
    for ax in axes.flat:
        ax.set_axis_off()
    c = next(s["data"] for s in j["steps"] if s["key"] == "correct")
    fig.suptitle(f"{name}: age {c['age']:.0f}, retinal age {c['retinal_age']}, gap {c['corrected_gap']:+.1f} y  "
                 "(research prototype, not a diagnosis)", color="#f3efe8", fontsize=12)  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out / "contact_sheet.png", dpi=110, facecolor=fig.get_facecolor())
    print(f"saved -> {out}  ({j['elapsed']:.0f} s{', ' + j['error'] if j['error'] else ''})")


if __name__ == "__main__":
    main()
