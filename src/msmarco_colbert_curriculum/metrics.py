from __future__ import annotations

import math
import random
from typing import Dict, List, Sequence, Tuple


def _dcg(relevances: Sequence[int]) -> float:
    out = 0.0
    for i, rel in enumerate(relevances, start=1):
        if rel > 0:
            out += (2**rel - 1) / math.log2(i + 1)
    return out


def compute_query_rr_at_k(
    ranked: List[Tuple[str, float]],
    rels: Dict[str, int],
    k: int = 10,
) -> float:
    for i, (pid, _) in enumerate(ranked[:k], start=1):
        if rels.get(pid, 0) > 0:
            return 1.0 / i
    return 0.0


def compute_metrics(
    runs: Dict[str, List[Tuple[str, float]]],
    qrels: Dict[str, Dict[str, int]],
) -> Dict[str, float]:
    qids = sorted(set(qrels.keys()) & set(runs.keys()))
    if not qids:
        raise ValueError("No overlapping query IDs between runs and qrels")

    mrr_vals: List[float] = []
    ndcg_vals: List[float] = []
    recall100_vals: List[float] = []
    recall1000_vals: List[float] = []

    for qid in qids:
        ranked = runs[qid]
        rels = qrels[qid]
        rel_set = {pid for pid, rel in rels.items() if rel > 0}

        mrr_vals.append(compute_query_rr_at_k(ranked, rels, k=10))

        top10 = ranked[:10]
        rel10 = [rels.get(pid, 0) for pid, _ in top10]
        idcg10 = _dcg(sorted(rels.values(), reverse=True)[:10])
        ndcg_vals.append((_dcg(rel10) / idcg10) if idcg10 > 0 else 0.0)

        got100 = len(rel_set & {pid for pid, _ in ranked[:100]})
        got1000 = len(rel_set & {pid for pid, _ in ranked[:1000]})
        total_rel = max(1, len(rel_set))
        recall100_vals.append(got100 / total_rel)
        recall1000_vals.append(got1000 / total_rel)

    return {
        "mrr@10": float(sum(mrr_vals) / len(mrr_vals)),
        "ndcg@10": float(sum(ndcg_vals) / len(ndcg_vals)),
        "recall@100": float(sum(recall100_vals) / len(recall100_vals)),
        "recall@1000": float(sum(recall1000_vals) / len(recall1000_vals)),
    }


def per_query_rr(
    runs: Dict[str, List[Tuple[str, float]]],
    qrels: Dict[str, Dict[str, int]],
    k: int = 10,
) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for qid, rels in qrels.items():
        ranked = runs.get(qid, [])
        out[qid] = compute_query_rr_at_k(ranked, rels, k=k)
    return out


def paired_randomization_test(
    rr_a: Dict[str, float],
    rr_b: Dict[str, float],
    trials: int,
    seed: int,
) -> Dict[str, float]:
    qids = sorted(set(rr_a.keys()) & set(rr_b.keys()))
    if not qids:
        raise ValueError("No overlapping query IDs for significance test")

    arr_a = [rr_a[q] for q in qids]
    arr_b = [rr_b[q] for q in qids]
    observed = abs(sum(arr_a) / len(arr_a) - sum(arr_b) / len(arr_b))

    rng = random.Random(seed)
    extreme = 0
    for _ in range(trials):
        sim_a = []
        sim_b = []
        for a, b in zip(arr_a, arr_b):
            if rng.random() < 0.5:
                sim_a.append(a)
                sim_b.append(b)
            else:
                sim_a.append(b)
                sim_b.append(a)
        diff = abs(sum(sim_a) / len(sim_a) - sum(sim_b) / len(sim_b))
        if diff >= observed:
            extreme += 1

    p_value = (extreme + 1) / (trials + 1)
    return {
        "observed_abs_mrr_diff": observed,
        "p_value": p_value,
        "trials": trials,
    }
