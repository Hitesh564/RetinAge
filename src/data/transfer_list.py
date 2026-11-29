"""List the data files another machine needs (paths relative to data_root), for tar + scp.

Writes ``outputs/transfer/data_files.txt``: the annotation files plus every image in the master
table (BRSET images without an age are not needed and are left out). Then, on Windows::

    tar -cf rag_data.tar -C Data -T outputs/transfer/data_files.txt
    scp rag_data.tar outputs/tables/master_table.csv <user>@<server>:<project>/

Usage::

    python -m src.data.transfer_list --config configs/config.yaml
"""

from __future__ import annotations

import pandas as pd

from src.common import get_logger, load_config, stage_parser, start_run_log

log = get_logger("transfer_list")


def main(argv: list[str] | None = None) -> None:
    args = stage_parser(__doc__).parse_args(argv)
    cfg = load_config(args.config)
    start_run_log(cfg, __file__)
    df = pd.read_csv(cfg.artefact("master_table", mkdir=False), usecols=["image_path"])

    files = [cfg["odir"]["annotations"], cfg["brset"]["labels"], *df["image_path"].tolist()]
    missing = [f for f in files if not cfg.data_path(f).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} listed files are missing, e.g. {missing[:3]}")

    out = cfg.output_root / "transfer" / "data_files.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(files) + "\n", encoding="utf-8")
    size_gb = sum(cfg.data_path(f).stat().st_size for f in files) / 1e9
    log.info("Wrote %s: %d files, %.1f GB", out, len(files), size_gb)


if __name__ == "__main__":
    main()
