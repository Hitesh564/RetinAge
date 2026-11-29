"""Shared helpers: config loading, path resolution, standard artefact names, logging.

Every stage module follows the same pattern::

    from src.common import stage_parser, load_config, get_logger

    def main(argv=None):
        args = stage_parser(__doc__).parse_args(argv)
        cfg = load_config(args.config)
        ...

    if __name__ == "__main__":
        main()
"""

from __future__ import annotations

import argparse
import copy
import logging
import platform
import random
import subprocess
import sys
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "config.yaml"

# Split labels written by Stage 2.
HEALTHY_TRAIN = "healthy_train"
HEALTHY_VAL = "healthy_val"
HEALTHY_TEST = "healthy_test"
DISEASE_POOL = "disease_pool"
EXCLUDED_QUALITY = "excluded_quality"
SPLITS = (HEALTHY_TRAIN, HEALTHY_VAL, HEALTHY_TEST, DISEASE_POOL, EXCLUDED_QUALITY)

# Age models compared in the project. "ridge" = frozen RETFound + ridge (approach A, plain file
# names); "finetune" = RETFound with the last blocks unfrozen (approach C, files suffixed _finetune).
DEFAULT_MODEL = "ridge"
MODELS = ("ridge", "finetune")

# Standard artefact locations, relative to output_root. Stages refer to these keys only,
# so a file name is defined exactly once.
ARTEFACTS: dict[str, str] = {
    # Stage 1-2
    "master_table": "tables/master_table.csv",
    "master_summary": "tables/master_summary.csv",
    "split_summary": "tables/split_summary.csv",
    # Stage 3
    "embeddings_dir": "embeddings",
    "embeddings_smoketest_dir": "embeddings_smoketest",
    # Stage 4
    "ridge_model": "models/ridge_age_model.joblib",
    "age_predictions": "tables/age_predictions.csv",
    "age_metrics": "tables/age_model_metrics.json",
    "test_subgroup_metrics": "tables/test_metrics_by_subgroup.csv",
    # Approach C (fine-tuning)
    "finetune_checkpoint": "models/retfound_finetuned.pt",
    "finetune_history": "tables/finetune_history.csv",
    "fig_finetune_curve": "figures/finetune_curve.png",
    "model_comparison": "tables/model_comparison.csv",
    # Stage 5
    "gaps": "tables/gaps.csv",
    "bias_correction": "tables/bias_correction.json",
    "fig_bias_correction": "figures/gap_bias_correction.png",
    # Stage 6
    "gap_by_group": "tables/gap_by_group.csv",
    "fig_gap_by_group": "figures/gap_by_group.png",
    "fig_gap_vs_dm_years": "figures/gap_vs_diabetes_years.png",
    "gap_vs_dm_years": "tables/gap_vs_diabetes_years.csv",
    "gap_vs_dm_years_trend": "tables/gap_vs_diabetes_years_trend.json",
    "fairness": "tables/fairness.csv",
    # Stage 7-8
    "automorph_dir": "automorph",
    "gaps_biomarkers": "tables/gaps_biomarkers.csv",
    "biomarkers": "tables/biomarkers_per_image.csv",
    "biomarker_missing": "tables/biomarker_missing.csv",
    "normative_summary": "tables/normative_summary.csv",
    "normative_models": "models/normative_models.joblib",
    # Stage 9
    "gap_linear_coefficients": "tables/gap_linear_coefficients.csv",
    "gap_xgb_cv": "tables/gap_xgb_cv.csv",
    "gap_linear_summary": "tables/gap_linear_summary.json",
    "gap_xgb_summary": "tables/gap_xgb_summary.json",
    "fig_shap_dependence": "figures/shap_dependence_top3.png",
    "fig_shap_waterfalls": "figures/shap_waterfall_examples.png",
    "fig_shap_beeswarm": "figures/shap_beeswarm.png",
    "fig_shap_bar": "figures/shap_bar.png",
    "fig_linear_coefficients": "figures/linear_coefficients.png",
    "fig_biomarker_z_by_group": "figures/biomarker_z_by_group.png",
    # Stage 10
    "occlusion_dir": "explain/occlusion",
    "occlusion_index": "tables/occlusion_per_image.csv",
    "region_enrichment_per_image": "tables/region_enrichment_per_image.csv",
    "deletion_per_image": "tables/deletion_per_image.csv",
    "deletion_summary": "tables/deletion_summary.json",
    "fig_occlusion_examples": "figures/occlusion_examples.png",
    "region_enrichment": "tables/region_enrichment.csv",
    "fig_region_enrichment": "figures/region_enrichment.png",
    "fig_deletion_curve": "figures/deletion_curve.png",
    # Stage 12
    "report_cards_dir": "report_cards",
}


# --------------------------------------------------------------------------- config


def _deep_merge(base: dict, override: Mapping) -> dict:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _read_yaml_with_inherit(path: Path, _seen: frozenset[Path] = frozenset()) -> dict:
    path = path.resolve()
    if path in _seen:
        raise ValueError(f"Circular 'inherit' in config: {path}")
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    parent = data.pop("inherit", None)
    if parent is None:
        return data
    base = _read_yaml_with_inherit(path.parent / parent, _seen | {path})
    return _deep_merge(base, data)


def _resolve(p: str | Path) -> Path:
    p = Path(p).expanduser()
    return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()


@dataclass(frozen=True)
class Config:
    """Read-only view of the YAML config with path helpers."""

    raw: dict[str, Any]
    source: Path

    def __getitem__(self, key: str) -> Any:
        return self.raw[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.raw.get(key, default)

    @property
    def data_root(self) -> Path:
        return _resolve(self.raw["data_root"])

    @property
    def output_root(self) -> Path:
        return _resolve(self.raw["output_root"])

    def data_path(self, *parts: str | Path) -> Path:
        """Path inside data_root (data is read-only; never written to)."""
        return self.data_root.joinpath(*parts)

    def project_path(self, *parts: str | Path) -> Path:
        """Path relative to the project root unless already absolute."""
        return _resolve(Path(*parts))

    def artefact(self, key: str, mkdir: bool = True, tag: str | None = None) -> Path:
        """Standard output path for `key` (see ARTEFACTS). Creates the parent folder.

        `tag` names the age model when several are compared: ``gaps.csv`` -> ``gaps_finetune.csv``.
        No tag (or the default model tag) gives the plain name.
        """
        if key not in ARTEFACTS:
            raise KeyError(f"Unknown artefact '{key}'. Known: {sorted(ARTEFACTS)}")
        path = self.output_root / ARTEFACTS[key]
        if tag and tag != DEFAULT_MODEL:
            path = path.with_name(f"{path.stem}_{tag}{path.suffix}")
        if mkdir:
            target = path if key.endswith("_dir") else path.parent
            target.mkdir(parents=True, exist_ok=True)
        return path


def load_config(path: str | Path | None = None) -> Config:
    """Load a YAML config, following `inherit:` chains. Defaults to configs/config.yaml."""
    path = _resolve(path) if path is not None else DEFAULT_CONFIG
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    raw = _read_yaml_with_inherit(path)
    for required in ("data_root", "output_root"):
        if required not in raw:
            raise KeyError(f"Config {path} is missing '{required}'")
    return Config(raw=raw, source=path)


# --------------------------------------------------------------------------- CLI / runtime


def stage_parser(description: str | None = None) -> argparse.ArgumentParser:
    """Argument parser with the shared --config flag; stages add their own flags."""
    parser = argparse.ArgumentParser(
        description=(description or "").strip().splitlines()[0] if description else None
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG),
        help="Path to the YAML config (default: configs/config.yaml)",
    )
    return parser


_LOGGER_NAMES: set[str] = set()
_FILE_HANDLER: logging.FileHandler | None = None


def get_logger(name: str) -> logging.Logger:
    """Console logger with a consistent format; safe to call repeatedly."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s", "%H:%M:%S")
        )
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    _LOGGER_NAMES.add(name)
    if _FILE_HANDLER is not None and _FILE_HANDLER not in logger.handlers:
        logger.addHandler(_FILE_HANDLER)
    return logger


def _git_state() -> str:
    try:
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT,
                             capture_output=True, text=True, timeout=10).stdout.strip()  # fmt: skip
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=PROJECT_ROOT,
                               capture_output=True, text=True, timeout=10).stdout.strip()  # fmt: skip
        return f"{rev or 'unknown'}{' (uncommitted changes)' if dirty else ''}"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def start_run_log(cfg: Config, script: str) -> Path:
    """Also write this run's log to outputs/logs/<timestamp>_<stage>.log (evidence for every result).

    Call once at the start of a stage's main(): ``start_run_log(cfg, __file__)``.
    """
    global _FILE_HANDLER
    stage = Path(script).stem
    log_dir = cfg.output_root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    path = log_dir / f"{time.strftime('%Y%m%d-%H%M%S')}_{stage}.log"
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(
        logging.Formatter(
            "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s", "%Y-%m-%d %H:%M:%S"
        )
    )
    for name in _LOGGER_NAMES:  # one run log per process: replace any previous one
        lg = logging.getLogger(name)
        if _FILE_HANDLER is not None:
            lg.removeHandler(_FILE_HANDLER)
        lg.addHandler(handler)
    if _FILE_HANDLER is not None:
        _FILE_HANDLER.close()
    _FILE_HANDLER = handler
    header = get_logger("run")
    header.info(
        "command : %s", " ".join([Path(sys.executable).name, "-m", f"src...{stage}", *sys.argv[1:]])
    )
    header.info("config  : %s", cfg.source)
    header.info("git     : %s", _git_state())
    header.info("host    : %s | python %s", platform.node(), platform.python_version())
    return path


def set_seed(seed: int) -> None:
    """Seed python, numpy and (if installed) torch."""
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 - seeds libraries that still use the global RNG
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
