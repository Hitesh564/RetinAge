"""Run pipeline stages back to back, unattended (e.g. overnight on the laptop).

Each step is a ``python -m <module>`` call with the shared config. A step whose outputs already exist
is skipped (so the chain can be restarted after a crash or reboot); the chain stops at the first
failure. ``--wait-embeddings`` first waits until Stage 3 has written all its parts.

Every step writes its own log in outputs/logs/ (see src.common.start_run_log); this runner also
writes ``outputs/logs/<timestamp>_run_pipeline.log`` with the order, timings and exit codes.

Usage::

    python -m src.run_pipeline --steps age_model --wait-embeddings
    python -m src.run_pipeline --steps automorph
    python -m src.run_pipeline --list
"""

from __future__ import annotations

import subprocess
import sys
import time
from dataclasses import dataclass, field

import pandas as pd

from src.common import Config, get_logger, load_config, stage_parser, start_run_log

log = get_logger("run_pipeline")


@dataclass
class Step:
    name: str
    module: str
    args: list[str] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)  # artefact keys; all present -> skip


GROUPS: dict[str, list[Step]] = {
    "age_model": [
        Step("ridge", "src.age_model.fit_ridge", outputs=["ridge_model", "age_metrics"]),
        Step("torch_check", "src.age_model.torch_age_model", ["--check"]),
        Step("bias", "src.gap.bias_correction", outputs=["gaps", "bias_correction"]),
        Step("groups", "src.analysis.disease_groups", outputs=["gap_by_group"]),
        Step("fairness", "src.analysis.fairness", outputs=["fairness"]),
    ],
    "automorph": [
        Step("automorph_batches", "src.vessels.prepare_automorph_batches"),
        Step("automorph", "src.vessels.run_automorph_local", ["--batches", "pilot", "all"]),
    ],
    "explain": [
        Step("import_automorph", "src.vessels.import_automorph"),
        Step("normative_z", "src.vessels.normative_z"),
        Step("gap_linear", "src.explain.gap_linear"),
        Step("gap_xgb_shap", "src.explain.gap_xgb_shap"),
        Step("occlusion", "src.explain.occlusion", ["--n", "45"]),
        Step("region_enrichment", "src.explain.region_enrichment"),
        Step("deletion_test", "src.explain.deletion_test"),
        Step("report_cards", "src.report.report_card", ["--showcase", "12"]),
    ],
}


def expected_parts(cfg: Config) -> int:
    n = len(pd.read_csv(cfg.artefact("master_table", mkdir=False), usecols=["image_id"]))
    return -(-n // int(cfg["embeddings"]["chunk_size"]))


def wait_for_embeddings(cfg: Config, poll_s: int = 300) -> None:
    emb_dir = cfg.artefact("embeddings_dir")
    need = expected_parts(cfg)
    while True:
        have = len([p for p in emb_dir.glob("part_*.npz") if ".tmp" not in p.name])
        if have >= need:
            log.info("Embeddings complete: %d/%d parts", have, need)
            return
        log.info(
            "Waiting for embeddings: %d/%d parts (next check in %d min)", have, need, poll_s // 60
        )
        time.sleep(poll_s)


def run_step(step: Step, config: str, cfg: Config, force: bool) -> bool:
    if (
        step.outputs
        and not force
        and all(cfg.artefact(k, mkdir=False).exists() for k in step.outputs)
    ):
        log.info("[skip] %s: outputs already exist", step.name)
        return True
    cmd = [sys.executable, "-m", step.module, "--config", config, *step.args]
    log.info("[run ] %s: %s", step.name, " ".join(cmd[1:]))
    t0 = time.time()
    code = subprocess.call(cmd)
    log.info(
        "[%s] %s: exit %d after %.1f min",
        "done" if code == 0 else "FAIL",
        step.name,
        code,
        (time.time() - t0) / 60,
    )
    return code == 0


def main(argv: list[str] | None = None) -> int:
    parser = stage_parser(__doc__)
    parser.add_argument("--steps", nargs="+", default=["age_model"], choices=sorted(GROUPS))
    parser.add_argument(
        "--wait-embeddings", action="store_true", help="wait for Stage 3 to finish first"
    )
    parser.add_argument("--force", action="store_true", help="re-run steps whose outputs exist")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args(argv)
    if args.list:
        for g, steps in GROUPS.items():
            print(g + ": " + " -> ".join(s.name for s in steps))
        return 0
    cfg = load_config(args.config)
    start_run_log(cfg, __file__)
    if args.wait_embeddings:
        wait_for_embeddings(cfg)
    for group in args.steps:
        for step in GROUPS[group]:
            if not run_step(step, args.config, cfg, args.force):
                log.error("Stopping: step '%s' failed (see its log in outputs/logs/)", step.name)
                return 1
    log.info("All requested steps finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())
