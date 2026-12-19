"""Command-line interface: ``protpipe <stage> --config study.yaml``."""

from __future__ import annotations

import argparse
import logging
import sys
import time

from .config import load_config


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
                        datefmt="%H:%M:%S", stream=sys.stdout)
    for noisy in ("matplotlib", "numba", "fontTools", "gseapy", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="protpipe", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_ in [("qc", "Stage 1: QC, normalization and batch correction"),
                        ("cluster", "Stage 2: PCA/UMAP, hierarchical clustering, consensus NMF"),
                        ("pathways", "Stage 3: differential abundance, ssGSEA, preranked GSEA"),
                        ("all", "Run stages 1-3")]:
        p = sub.add_parser(name, help=help_)
        p.add_argument("-c", "--config", required=True, help="study YAML file")
        p.add_argument("-i", "--input", help="override input.matrix")
        p.add_argument("-o", "--output", help="override output_dir")
        p.add_argument("-v", "--verbose", action="store_true")
    sim = sub.add_parser("simulate", help="Write a synthetic TMT demo dataset")
    sim.add_argument("-o", "--output", default="data/demo")
    sim.add_argument("--proteins", type=int, default=3000)
    sim.add_argument("--subjects", type=int, default=12)
    sim.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)
    _setup_logging(getattr(args, "verbose", False))

    if args.command == "simulate":
        from .simulate import write_demo

        paths = write_demo(args.output, n_proteins=args.proteins, n_subjects=args.subjects,
                           seed=args.seed)
        for k, v in paths.items():
            print(f"{k:7s} {v}")
        return 0

    from pathlib import Path

    overrides: dict = {}
    if args.input:  # CLI paths are relative to the working directory, not the config
        overrides.setdefault("input", {})["matrix"] = str(Path(args.input).resolve())
    if args.output:
        overrides["output_dir"] = str(Path(args.output).resolve())
    cfg = load_config(args.config, overrides)

    from . import pipeline

    stages = {"qc": [pipeline.run_qc_normalization],
              "cluster": [pipeline.run_clustering],
              "pathways": [pipeline.run_pathways],
              "all": [pipeline.run_qc_normalization, pipeline.run_clustering,
                      pipeline.run_pathways]}[args.command]
    for fn in stages:
        t0 = time.time()
        fn(cfg)
        logging.getLogger("protpipe").info("%s finished in %.0fs", fn.__name__, time.time() - t0)
    print(f"Results written to {cfg['output_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
