"""Configuration loading and defaults."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml


def load_config(config_path: str | Path) -> Dict[str, Any]:
    path = Path(config_path).resolve()
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if not isinstance(cfg, dict):
        raise ValueError(f"Config at {path} must be a mapping")

    cfg.setdefault("project", {})
    cfg["project"].setdefault("artifacts_dir", "artifacts")

    cfg.setdefault("seed", 13)
    cfg.setdefault("deterministic", True)
    cfg.setdefault("device", "cpu")

    cfg.setdefault("data", {})
    cfg["data"].setdefault("mode", "subset")
    cfg["data"].setdefault("raw_dir", "data/raw")
    cfg["data"].setdefault("processed_dir", "data/processed/subset")
    cfg["data"].setdefault("downloads", [])
    cfg["data"].setdefault("subset", {})
    cfg["data"]["subset"].setdefault("num_dev_queries", 500)
    cfg["data"]["subset"].setdefault("num_train_triples", 50000)

    cfg.setdefault("training", {})
    cfg["training"].setdefault("output_dir", "artifacts/checkpoints")
    cfg["training"].setdefault("embedding_dim", 128)
    cfg["training"].setdefault("max_query_len", 32)
    cfg["training"].setdefault("max_passage_len", 180)
    cfg["training"].setdefault("batch_size", 32)
    cfg["training"].setdefault("gradient_accumulation_steps", 1)
    cfg["training"].setdefault("num_epochs", 4)
    cfg["training"].setdefault("learning_rate", 3e-6)
    cfg["training"].setdefault("weight_decay", 0.01)
    cfg["training"].setdefault("ann_candidates", 256)
    cfg["training"].setdefault("curriculum_start_epoch", 2)
    cfg["training"].setdefault("curriculum_refresh_fraction", 0.25)
    cfg["training"].setdefault("fixed_negative_pool_size", 64)

    cfg.setdefault("evaluation", {})
    cfg["evaluation"].setdefault("topk", 1000)
    cfg["evaluation"].setdefault("rerank_k", 200)
    cfg["evaluation"].setdefault("latency_trials", 100)
    cfg["evaluation"].setdefault("recall_target", 0.85)
    cfg["evaluation"].setdefault("randomization_trials", 10000)

    cfg.setdefault("bm25", {})
    cfg["bm25"].setdefault("tune", {})
    cfg["bm25"]["tune"].setdefault("k1_values", [0.6, 0.9, 1.2, 1.5])
    cfg["bm25"]["tune"].setdefault("b_values", [0.2, 0.4, 0.6, 0.8])

    cfg.setdefault("experiments", {})
    cfg["experiments"].setdefault(
        "run",
        [
            "curriculum_colbert",
            "baseline_bm25",
            "baseline_vanilla_colbert",
            "ablation_no_curriculum_fixed_negatives",
            "ablation_single_vector_mean_pooling",
        ],
    )

    cfg["_config_path"] = str(path)
    cfg["_repo_root"] = str(path.parent.parent.resolve())
    return cfg
