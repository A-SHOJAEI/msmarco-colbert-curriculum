"""Training pipeline: BM25 tuning and neural model training."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict

from msmarco_colbert_curriculum.data.io import (
    load_collection,
    load_qrels,
    load_queries,
    load_triples,
)
from msmarco_colbert_curriculum.experiment_specs import EXPERIMENT_CATALOG
from msmarco_colbert_curriculum.metrics import compute_metrics
from msmarco_colbert_curriculum.retrieval.bm25 import BM25Index, tune_bm25
from msmarco_colbert_curriculum.retrieval.neural import (
    select_device,
    train_neural_model,
)
from msmarco_colbert_curriculum.utils.files import ensure_dir, write_json
from msmarco_colbert_curriculum.utils.repro import set_reproducibility

logger = logging.getLogger(__name__)


def _resolve_data_paths(cfg: Dict[str, Any]) -> Dict[str, Path]:
    repo_root = Path(cfg["_repo_root"])
    processed = repo_root / cfg["data"]["processed_dir"]

    queries_train = processed / "queries.train.tsv"
    if not queries_train.exists():
        queries_train = processed / "queries.dev.tsv"

    return {
        "collection": processed / "collection.tsv",
        "queries_dev": processed / "queries.dev.tsv",
        "queries_train": queries_train,
        "qrels_dev": processed / "qrels.dev.tsv",
        "triples_train": processed / "triples.train.tsv",
    }


def run_training(cfg: Dict[str, Any]) -> Dict[str, Any]:
    set_reproducibility(seed=int(cfg["seed"]), deterministic=bool(cfg["deterministic"]))

    paths = _resolve_data_paths(cfg)
    collection = load_collection(paths["collection"])
    queries_dev = load_queries(paths["queries_dev"])
    queries_train = load_queries(paths["queries_train"])
    qrels_dev = load_qrels(paths["qrels_dev"])
    triples = load_triples(paths["triples_train"])

    logger.info(
        "Data loaded: %d passages, %d dev queries, %d train queries, %d triples",
        len(collection), len(queries_dev), len(queries_train), len(triples),
    )

    # BM25 baseline tuning
    logger.info("Tuning BM25 parameters on dev set")
    bm25 = BM25Index(collection)
    best_bm25 = tune_bm25(
        index=bm25,
        queries=queries_dev,
        qrels=qrels_dev,
        k1_values=cfg["bm25"]["tune"]["k1_values"],
        b_values=cfg["bm25"]["tune"]["b_values"],
        scorer=compute_metrics,
    )
    logger.info("Best BM25: k1=%.2f, b=%.2f, MRR@10=%.4f", best_bm25["k1"], best_bm25["b"], best_bm25["score"])

    bm25_runs = bm25.batch_retrieve(
        queries_dev,
        topk=int(cfg["evaluation"]["topk"]),
        k1=float(best_bm25["k1"]),
        b=float(best_bm25["b"]),
    )
    bm25_metrics = compute_metrics(bm25_runs, qrels_dev)

    device = select_device(str(cfg.get("device", "cpu")))
    logger.info("Training device: %s", device)

    # Train neural models
    requested_experiments = cfg["experiments"]["run"]
    train_outputs: Dict[str, Any] = {}
    for exp_id in requested_experiments:
        if exp_id not in EXPERIMENT_CATALOG:
            raise KeyError(f"Unknown experiment id: {exp_id}")
        if exp_id == "baseline_bm25":
            continue

        spec = EXPERIMENT_CATALOG[exp_id]
        logger.info("Training experiment: %s", exp_id)
        train_outputs[exp_id] = train_neural_model(
            experiment_id=exp_id,
            scoring=spec["scoring"],
            negative_mode=spec["negative_mode"],
            collection=collection,
            queries_train=queries_train,
            triples=triples,
            cfg=cfg,
            bm25=bm25,
            bm25_k1=float(best_bm25["k1"]),
            bm25_b=float(best_bm25["b"]),
            device=device,
        )

    artifacts_dir = ensure_dir(Path(cfg["_repo_root"]) / cfg["project"]["artifacts_dir"])
    payload = {
        "seed": int(cfg["seed"]),
        "deterministic": bool(cfg["deterministic"]),
        "device": str(device),
        "bm25_tuning": best_bm25,
        "bm25_dev_metrics": bm25_metrics,
        "experiments": train_outputs,
    }
    write_json(artifacts_dir / "train_summary.json", payload)
    return payload
