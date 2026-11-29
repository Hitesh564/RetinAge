"""Stage 7b: run AutoMorph on the laptop (CPU), batch by batch, without the parts we do not need.

Compared with AutoMorph's ``run.sh``:

* **M1 (quality, EfficientNet) is skipped**: quality comes from the dataset labels and only usable
  images are in the batches. The M0 images are copied into ``Results/M1/Good_quality/`` because the
  M2 modules read from there.
* **Only macula-centred features** are measured (M3 whole-image + zone B). The spec uses
  ``Macular_Features.csv`` for both datasets, so the 3 disc-centred scripts and zone C are skipped.
  The merge below reproduces AutoMorph's ``csv_merge.py`` output columns (zone-B columns get the
  ``_zone_b`` suffix; ``-1`` means "not measurable" and becomes empty).
* Everything else is AutoMorph unchanged: M0 crop/standardise, M2 vessel (10-model ensemble),
  artery/vein, optic disc/cup, M3 retipy measurements. On a machine without CUDA it picks the CPU.

Per batch (``outputs/automorph/runs/<batch>/``): ``images/`` (temporary copies), ``Results/``
(AutoMorph output: M0 images, M2 masks, M3 CSVs), ``logs/<step>.log`` (each step's console output),
``timing.json`` and a ``DONE`` marker. Finished batches are skipped and a crashed batch resumes after
its last finished step (``progress.json``). By default (``automorph.overlap_features``) the M3
feature steps of one batch run alongside the M2 networks of the next.

Usage::

    python -m src.vessels.run_automorph_local --batches pilot
    python -m src.vessels.run_automorph_local --batches all --stop-at "2026-11-30 08:00"
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.common import PROJECT_ROOT, Config, get_logger, load_config, stage_parser, start_run_log

log = get_logger("stage7.automorph_local")

REPO = PROJECT_ROOT / "third_party" / "AutoMorph"
VENV_PY = (
    PROJECT_ROOT
    / "third_party"
    / "automorph-venv"
    / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
)
SINGLE_MODEL_STEPS = ("M2_vessel", "M2_artery_vein")
LAUNCHER = Path(__file__).with_name("automorph_posix_launcher.py")  # fixes Windows paths in M3
KEYS = [
    "Name",
    "Disc_height",
    "Disc_width",
    "Cup_height",
    "Cup_width",
    "CDR_vertical",
    "CDR_horizontal",
]

# (step name, working dir relative to the AutoMorph repo, arguments to python)
STEPS = [
    ("resolution", ".", ["generate_resolution.py"]),
    ("data_dirs", ".", ["automorph_data.py"]),
    ("M0_preprocess", "M0_Preprocess", ["EyeQ_process_main.py"]),
    ("M1_skip", None, []),
    ("M2_vessel", "M2_Vessel_seg", [
        "test_outside_integrated.py", "--epochs=1", "--batchsize=8", "--learning_rate=2e-4",
        "--validation_ratio=10.0", "--alpha=0.08", "--beta=1.1", "--gamma=0.5", "--dataset=ALL-SIX",
        "--dataset_test=ALL-SIX", "--uniform=True", "--jn=20210630_uniform_thres40_ALL-SIX",
        "--worker_num=2", "--save_model=best", "--train_test_mode=test", "--pre_threshold=40.0",
        "--seed_num=42", "--out_test={data}/Results/M2/binary_vessel/"]),
    ("M2_artery_vein", "M2_Artery_vein", [
        "test_outside.py", "--batch-size=8", "--dataset=ALL-AV", "--job_name=20210724_ALL-AV_randomseed",
        "--checkstart=1401", "--uniform=True"]),
    ("M2_disc_cup", "M2_lwnet_disc_cup", [
        "generate_av_results.py", "--config_file", "experiments/wnet_All_three_1024_disc_cup/30/config.cfg",
        "--im_size", "512", "--device", "{device}"]),
    # same script, second half: crop vessel maps around disc/macula (single core, see launcher)
    ("M2_disc_centre", "M2_lwnet_disc_cup", [
        "generate_av_results.py", "--config_file", "experiments/wnet_All_three_1024_disc_cup/30/config.cfg",
        "--im_size", "512", "--device", "{device}"]),
    ("M3_macular_whole", "M3_feature_whole_pic/retipy", ["create_datasets_macular_centred.py"]),
    ("M3_macular_zone_b", "M3_feature_zone/retipy", ["create_datasets_macular_centred_B.py"]),
    ("merge_macular", None, []),
]  # fmt: skip


def merge_macular(data: Path) -> Path:
    """AutoMorph's csv_merge.py, macular part only, without zone C."""
    base = data / "Results" / "M3" / "Macular_centred"

    def read(name: str) -> pd.DataFrame:
        # one row per image even if a path-style Name slipped through (artery/vein/binary rows)
        d = pd.read_csv(base / name)
        d["Name"] = d["Name"].astype(str).str.replace("\\", "/", regex=False).str.split("/").str[-1]
        return d.groupby("Name", as_index=False).first()

    whole = read("Macular_Measurement.csv")
    zone_b = read("Macular_Zone_B_Measurement.csv")
    zone_b = zone_b.rename(columns={c: f"{c}_zone_b" for c in zone_b.columns if c not in KEYS})
    merged = whole.merge(zone_b, how="outer", on=KEYS)
    merged = merged.replace(-1, float("nan"))
    out = data / "Results" / "M3" / "Macular_Features.csv"
    merged.to_csv(out, index=False)
    return out


def copy_good_quality(data: Path) -> int:
    src, dst = data / "Results" / "M0" / "images", data / "Results" / "M1" / "Good_quality"
    dst.mkdir(parents=True, exist_ok=True)
    n = 0
    for p in src.glob("*.png"):
        shutil.copy2(p, dst / p.name)
        n += 1
    return n


DISC_STAGE = {"M2_disc_cup": {"AUTOMORPH_DISC_STAGE": "segment"},
              "M2_disc_centre": {"AUTOMORPH_DISC_STAGE": "centre"}}  # fmt: skip
FEATURE_STEPS = ("M2_disc_centre", "M3_macular_whole", "M3_macular_zone_b", "merge_macular")


def run_batch(cfg: Config, batch: str, device: str, until_features: bool = False) -> dict | None:
    """Run (or resume) one batch. ``until_features=True`` stops before the M3 feature steps and
    returns None; a second call finishes the batch (this is how the network and feature steps of
    consecutive batches overlap)."""
    root = cfg.artefact("automorph_dir")
    run = root / "runs" / batch
    if (run / "DONE").exists():
        log.info("%s: already done, skipping", batch)
        return json.loads((run / "timing.json").read_text(encoding="utf-8"))
    lst = root / "batches" / f"{batch}.txt"
    if not lst.exists():
        raise FileNotFoundError(f"{lst} missing; run src.vessels.prepare_automorph_batches first")
    rel = [line for line in lst.read_text(encoding="utf-8").splitlines() if line.strip()]

    # Resume: a crashed batch keeps the steps it finished (marker per step, same image list).
    progress = run / "progress.json"
    finished: list[str] = []
    step_seconds: dict[str, float] = {}
    if progress.exists() and (run / "images").is_dir():
        state = json.loads(progress.read_text(encoding="utf-8"))
        if state.get("images") == rel:
            finished = state.get("finished_steps", [])
            step_seconds = state.get("step_seconds", {})
    if finished:
        log.info("%s: resuming after %s", batch, finished[-1])
    else:
        for sub in ("images", "Results", "logs"):
            shutil.rmtree(run / sub, ignore_errors=True)
        (run / "images").mkdir(parents=True)
        (run / "logs").mkdir()
        for r in rel:
            shutil.copy2(cfg.data_path(r), run / "images" / Path(r).name)

    def mark_done(step: str, seconds: float) -> None:
        finished.append(step)
        step_seconds[step] = round(seconds, 1)
        progress.write_text(json.dumps({"images": rel, "finished_steps": finished,
                                        "step_seconds": step_seconds}), encoding="utf-8")  # fmt: skip

    env = {**os.environ, "AUTOMORPH_DATA": str(run), "PYTHONPATH": ".", "PYTHONIOENCODING": "utf-8",
        "AUTOMORPH_SINGLE_MODEL": "1" if cfg["automorph"].get("single_model") else "0",
           "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "0")}  # fmt: skip
    timing = {
        "batch": batch,
        "images": len(rel),
        "device": device,
        "single_model": bool(cfg["automorph"].get("single_model")),
        "steps": step_seconds,
    }
    log.info("%s: %d images -> %s", batch, len(rel), run)
    for name, cwd, args in STEPS:
        if name in finished:
            continue
        if until_features and name in FEATURE_STEPS:
            log.info("%s: networks done; features run alongside the next batch", batch)
            return None
        t0 = time.time()
        if name == "M1_skip":
            n = copy_good_quality(run)
            log.info(
                "  %-18s %d M0 images -> Results/M1/Good_quality (quality model skipped)", name, n
            )
        elif name == "merge_macular":
            out = merge_macular(run)
            log.info("  %-18s %s", name, out.name)
        else:
            script, *rest = (a.format(data=run.as_posix(), device=device) for a in args)
            cmd = [str(VENV_PY), str(LAUNCHER), script, *rest]
            with open(run / "logs" / f"{name}.log", "w", encoding="utf-8") as fh:
                # single-network mode only for the two heavy ensembles; the disc/cup ensemble
                # (8 tiny networks) stays complete because it matters for finding the disc
                step_env = {
                    **env,
                    "AUTOMORPH_SINGLE_MODEL": env["AUTOMORPH_SINGLE_MODEL"]
                    if name in SINGLE_MODEL_STEPS
                    else "0",
                    # networks: 10 threads (the 2 slow low-power cores do not help, benchmarked);
                    # background feature steps are single-threaded anyway
                    "OMP_NUM_THREADS": "10" if name not in FEATURE_STEPS else "1",
                    **DISC_STAGE.get(name, {}),
                }
                code = subprocess.call(
                    cmd, cwd=REPO / cwd, env=step_env, stdout=fh, stderr=subprocess.STDOUT
                )
            if code != 0:
                raise RuntimeError(
                    f"{batch}: step {name} failed (exit {code}); see {run / 'logs' / (name + '.log')}"
                )
            if name == "resolution":
                listed = len(pd.read_csv(run / "resolution_information.csv"))
                if listed != len(rel):  # AutoMorph silently skips unlisted images
                    raise RuntimeError(
                        f"resolution_information.csv lists {listed} of {len(rel)} images"
                    )
        dt = time.time() - t0
        log.info("  %s %-18s %.0f s", batch, name, dt)
        mark_done(name, dt)

    m0_names = {p.stem for p in (run / "Results" / "M0" / "images").glob("*.png")}
    m0 = len(m0_names)
    feats = pd.read_csv(run / "Results" / "M3" / "Macular_Features.csv")
    feat_names = {Path(str(n)).stem for n in feats["Name"]}
    failures = [{"image_id": Path(r).stem, "failed_at": "M0_preprocess" if Path(r).stem not in m0_names else "M3_features"}
                for r in rel if Path(r).stem not in feat_names]  # fmt: skip
    pd.DataFrame(failures, columns=["image_id", "failed_at"]).to_csv(
        run / "failures.csv", index=False
    )
    if failures:
        log.warning("%s: %d of %d images have no features (AutoMorph dropped them): %s",
                    batch, len(failures), len(rel), [f["image_id"] for f in failures[:5]])  # fmt: skip
    timing.update({"m0_images": m0, "feature_rows": int(len(feats)), "failed": len(failures), "seconds": round(sum(step_seconds.values()), 1),
                   "seconds_per_image": round(sum(step_seconds.values()) / max(1, len(rel)), 2),
                   "finished": datetime.now().isoformat(timespec="seconds")})  # fmt: skip
    shutil.rmtree(run / "images")  # copies of the originals
    shutil.rmtree(
        run / "Results" / "M1" / "Good_quality", ignore_errors=True
    )  # copies of M0 images
    (run / "timing.json").write_text(json.dumps(timing, indent=2), encoding="utf-8")
    (run / "DONE").write_text(timing["finished"], encoding="utf-8")
    log.info("%s done: %d/%d images with features, %.1f min (%.1f s/image)", batch, len(feats), len(rel),
             timing["seconds"] / 60, timing["seconds_per_image"])  # fmt: skip
    return timing


def main(argv: list[str] | None = None) -> list[dict]:
    parser = stage_parser(__doc__)
    parser.add_argument(
        "--batches", nargs="+", default=["pilot"], help="pilot | all | batch_000 ..."
    )
    parser.add_argument(
        "--device", default="cpu", help="passed to the disc/cup step; others auto-detect"
    )
    parser.add_argument(
        "--stop-at", default=None, help='do not START a new batch after "YYYY-MM-DD HH:MM"'
    )
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    start_run_log(cfg, __file__)
    if not VENV_PY.exists() or not REPO.exists():
        raise FileNotFoundError(f"AutoMorph not set up: need {REPO} and {VENV_PY}")

    all_batches = sorted(
        p.stem for p in (cfg.artefact("automorph_dir") / "batches").glob("batch_*.txt")
    )
    batches = [x for b in args.batches for x in (all_batches if b == "all" else [b])]
    def current_deadline() -> tuple[str | None, datetime | None]:
        # re-read before every batch, so the cut-off can be moved in config.yaml while running
        stop = args.stop_at or load_config(args.config)["automorph"].get("stop_at")
        return stop, (datetime.strptime(stop, "%Y-%m-%d %H:%M") if stop else None)

    overlap = cfg["automorph"].get("overlap_features", True)
    done: list[dict] = []
    # The M3 feature steps are single-threaded Python; the M2 networks use every core. With
    # overlap, batch N's features run in a background thread while batch N+1's networks run.
    workers = int(cfg["automorph"].get("feature_workers", 2))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending: list[Future] = []
        for b in batches:
            stop_at, deadline = current_deadline()
            if (
                deadline
                and datetime.now() >= deadline
                and not (cfg.artefact("automorph_dir") / "runs" / b / "DONE").exists()
            ):
                log.info("Deadline %s reached; not starting %s", stop_at, b)
                break
            if not overlap:
                done.append(run_batch(cfg, b, args.device))
                continue
            finished = run_batch(cfg, b, args.device, until_features=True)
            while len(pending) >= workers:  # at most `workers` batches waiting for features
                done.append(pending.pop(0).result())
            if finished is not None:  # already DONE
                done.append(finished)
            else:
                pending.append(pool.submit(run_batch, cfg, b, args.device))
        for f in pending:
            done.append(f.result())
    n = sum(t.get("feature_rows", 0) for t in done)
    log.info("Finished %d batches, %d images with features", len(done), n)
    return done


if __name__ == "__main__":
    main()
