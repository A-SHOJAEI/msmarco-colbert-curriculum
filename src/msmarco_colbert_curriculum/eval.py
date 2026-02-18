"""Evaluation pipeline: compute retrieval metrics, latency benchmarks, and significance tests."""
from __future__ import annotations

import logging
import pickle
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import torch

from msmarco_colbert_curriculum.data.io import load_collection, load_qrels, load_queries
from msmarco_colbert_curriculum.experiment_specs import (
    ABLATION_DESCRIPTIONS,
    BASELINE_DESCRIPTION,
    EXPERIMENT_CATALOG,
    MODEL_DESCRIPTION,
)
from msmarco_colbert_curriculum.metrics import (
    compute_metrics,
    paired_randomization_test,
    per_query_rr,
)
from msmarco_colbert_curriculum.reporting import build_report_markdown
from msmarco_colbert_curriculum.retrieval.bm25 import BM25Index
from msmarco_colbert_curriculum.retrieval.neural import NeuralSearcher, load_checkpoint, select_device
from msmarco_colbert_curriculum.utils.files import ensure_dir, read_json, write_json

logger = logging.getLogger(__name__)

DEFAULT_RESEARCH_QUESTION = (
    "Can uncertainty-aware hard-negative curriculum learning improve "
    "ColBERT passage retrieval quality over fixed-negative training on MS MARCO?"
)


def _resolve_data_paths(cfg: Dict[str, Any]) -> Dict[str, Path]:
    repo_root = Path(cfg["_repo_root"])
    processed = repo_root / cfg["data"]["processed_dir"]
    return {
        "collection": processed / "collection.tsv",
        "queries_dev": processed / "queries.dev.tsv",
        "qrels_dev": processed / "qrels.dev.tsv",
    }


def _benchmark_retrieval(
    retrieve_fn: Callable[[str], List[Tuple[str, float]]],
    queries: Dict[str, str],
    trials: int,
    device: torch.device,
) -> Dict[str, float]:
    qids = list(queries.keys())[: max(1, min(trials, len(queries)))]
    latencies = []

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t0_total = time.perf_counter()
    for qid in qids:
        t0 = time.perf_counter()
        retrieve_fn(queries[qid])
        latencies.append((time.perf_counter() - t0) * 1000.0)
    total = time.perf_counter() - t0_total

    arr = np.array(latencies, dtype=np.float64)
    p50 = float(np.percentile(arr, 50)) if len(arr) else 0.0
    p95 = float(np.percentile(arr, 95)) if len(arr) else 0.0
    qps = float(len(qids) / max(total, 1e-9))

    gpu_mb = 0.0
    if device.type == "cuda":
        gpu_mb = float(torch.cuda.max_memory_allocated(device) / (1024**2))

    return {
        "latency_ms_p50": p50,
        "latency_ms_p95": p95,
        "qps_raw": qps,
        "gpu_memory_mb": gpu_mb,
    }


def run_evaluation(cfg: Dict[str, Any]) -> Dict[str, Any]:
    repo_root = Path(cfg["_repo_root"])
    artifacts_dir = ensure_dir(repo_root / cfg["project"]["artifacts_dir"])
    train_summary_path = artifacts_dir / "train_summary.json"
    if not train_summary_path.exists():
        raise FileNotFoundError("Missing artifacts/train_summary.json. Run training first.")

    train_summary = read_json(train_summary_path)
    paths = _resolve_data_paths(cfg)

    collection = load_collection(paths["collection"])
    queries_dev = load_queries(paths["queries_dev"])
    qrels_dev = load_qrels(paths["qrels_dev"])

    topk = int(cfg["evaluation"]["topk"])
    trials = int(cfg["evaluation"]["latency_trials"])
    recall_target = float(cfg["evaluation"]["recall_target"])

    device = select_device(str(cfg.get("device", "cpu")))
    requested = cfg["experiments"]["run"]
    per_exp_runs: Dict[str, Dict[str, List[Tuple[str, float]]]] = {}
    results_experiments: Dict[str, Any] = {}

    indexes_dir = ensure_dir(artifacts_dir / "indexes")

    # BM25 baseline evaluation
    bm25 = BM25Index(collection)
    bm25_k1 = float(train_summary["bm25_tuning"]["k1"])
    bm25_b = float(train_summary["bm25_tuning"]["b"])

    if "baseline_bm25" in requested:
        logger.info("Evaluating baseline_bm25")
        bm25_runs = bm25.batch_retrieve(queries_dev, topk=topk, k1=bm25_k1, b=bm25_b)
        bm25_metrics = compute_metrics(bm25_runs, qrels_dev)

        bm25_index_path = indexes_dir / "baseline_bm25.pkl"
        with bm25_index_path.open("wb") as f:
            pickle.dump(
                {
                    "doc_lens": bm25.doc_lens,
                    "avg_doc_len": bm25.avg_doc_len,
                    "inverted": dict(bm25.inverted),
                    "df": bm25.df,
                },
                f,
                protocol=pickle.HIGHEST_PROTOCOL,
            )

        bm25_prod = _benchmark_retrieval(
            retrieve_fn=lambda q: bm25.retrieve(q, topk=topk, k1=bm25_k1, b=bm25_b),
            queries=queries_dev,
            trials=trials,
            device=torch.device("cpu"),
        )
        bm25_prod["index_size_mb"] = float(bm25_index_path.stat().st_size / (1024**2))
        bm25_prod["qps"] = bm25_prod["qps_raw"] if bm25_metrics["recall@100"] >= recall_target else 0.0

        per_exp_runs["baseline_bm25"] = bm25_runs
        results_experiments["baseline_bm25"] = {
            "kind": "baseline",
            "description": EXPERIMENT_CATALOG["baseline_bm25"]["description"],
            "metrics": bm25_metrics,
            "production": bm25_prod,
        }
        logger.info("BM25: MRR@10=%.4f", bm25_metrics["mrr@10"])

    # Neural model evaluations
    for exp_id in requested:
        if exp_id == "baseline_bm25":
            continue
        if exp_id not in EXPERIMENT_CATALOG:
            raise KeyError(f"Unknown experiment: {exp_id}")
        if exp_id not in train_summary["experiments"]:
            raise KeyError(f"Experiment {exp_id} missing from training summary")

        logger.info("Evaluating %s", exp_id)
        ckpt_path = Path(train_summary["experiments"][exp_id]["checkpoint"])
        bundle = load_checkpoint(ckpt_path, device=device)
        searcher = NeuralSearcher(
            bundle=bundle,
            collection=collection,
            device=device,
            ann_candidates=int(cfg["training"]["ann_candidates"]),
        )

        runs = searcher.batch_retrieve(queries_dev, topk=topk)
        metrics = compute_metrics(runs, qrels_dev)

        index_path = indexes_dir / f"{exp_id}.pt"
        torch.save(
            {
                "doc_ids": searcher.doc_ids,
                "mean_matrix": searcher.mean_matrix.cpu(),
                "scoring": bundle.scoring,
            },
            index_path,
        )

        prod = _benchmark_retrieval(
            retrieve_fn=lambda q, s=searcher: s.retrieve(q, topk=topk),
            queries=queries_dev,
            trials=trials,
            device=device,
        )
        prod["index_size_mb"] = float((index_path.stat().st_size + ckpt_path.stat().st_size) / (1024**2))
        prod["qps"] = prod["qps_raw"] if metrics["recall@100"] >= recall_target else 0.0

        per_exp_runs[exp_id] = runs
        results_experiments[exp_id] = {
            "kind": EXPERIMENT_CATALOG[exp_id]["kind"],
            "description": EXPERIMENT_CATALOG[exp_id]["description"],
            "metrics": metrics,
            "production": prod,
        }
        logger.info("%s: MRR@10=%.4f", exp_id, metrics["mrr@10"])

    # Significance tests
    sig: Dict[str, Any] = {}
    trials_sig = int(cfg["evaluation"]["randomization_trials"])
    seed = int(cfg["seed"])
    if "curriculum_colbert" in per_exp_runs and "baseline_bm25" in per_exp_runs:
        sig["curriculum_vs_bm25"] = paired_randomization_test(
            per_query_rr(per_exp_runs["curriculum_colbert"], qrels_dev),
            per_query_rr(per_exp_runs["baseline_bm25"], qrels_dev),
            trials=trials_sig,
            seed=seed,
        )
    if "curriculum_colbert" in per_exp_runs and "baseline_vanilla_colbert" in per_exp_runs:
        sig["curriculum_vs_vanilla_colbert"] = paired_randomization_test(
            per_query_rr(per_exp_runs["curriculum_colbert"], qrels_dev),
            per_query_rr(per_exp_runs["baseline_vanilla_colbert"], qrels_dev),
            trials=trials_sig,
            seed=seed + 17,
        )

    payload = {
        "project": {
            "name": cfg["project"].get("name", "msmarco-colbert-curriculum"),
            "title": cfg["project"].get("title", "ColBERT with Curriculum Learning for MS MARCO"),
        },
        "research_question": cfg["project"].get("research_question", DEFAULT_RESEARCH_QUESTION),
        "method": {
            "description": MODEL_DESCRIPTION,
            "primary_metric": "MRR@10",
            "secondary_metrics": ["nDCG@10", "Recall@100", "Recall@1000"],
        },
        "baseline": {
            "description": BASELINE_DESCRIPTION,
            "components": ["baseline_bm25", "baseline_vanilla_colbert"],
        },
        "ablations": ABLATION_DESCRIPTIONS,
        "experiments": results_experiments,
        "significance_tests": sig,
        "reproducibility": {
            "seed": int(cfg["seed"]),
            "deterministic": bool(cfg["deterministic"]),
            "device": str(device),
        },
    }

    results_path = artifacts_dir / "results.json"
    write_json(results_path, payload)

    report_md = build_report_markdown(payload)
    report_path = artifacts_dir / "report.md"
    report_path.write_text(report_md, encoding="utf-8")

    return payload
