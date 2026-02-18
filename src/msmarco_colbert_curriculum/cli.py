"""Command-line interface for the MS MARCO ColBERT curriculum learning pipeline."""
from __future__ import annotations

import argparse
import logging

from msmarco_colbert_curriculum.config import load_config
from msmarco_colbert_curriculum.data.pipeline import run_data_pipeline
from msmarco_colbert_curriculum.eval import run_evaluation
from msmarco_colbert_curriculum.report import run_report
from msmarco_colbert_curriculum.train import run_training


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="ColBERT with curriculum learning for MS MARCO passage retrieval"
    )
    parser.add_argument("command", choices=["data", "train", "eval", "report", "all"])
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument("--log-level", default="INFO", help="Logging level")
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(name)s %(levelname)s: %(message)s",
    )

    cfg = load_config(args.config)

    if args.command == "data":
        run_data_pipeline(cfg)
        return

    if args.command == "train":
        run_training(cfg)
        return

    if args.command == "eval":
        run_evaluation(cfg)
        return

    if args.command == "report":
        run_report(cfg)
        return

    if args.command == "all":
        run_data_pipeline(cfg)
        run_training(cfg)
        run_evaluation(cfg)
        run_report(cfg)
        return

    raise ValueError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    main()
