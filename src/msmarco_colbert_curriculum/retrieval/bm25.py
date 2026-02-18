from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Tuple

from msmarco_colbert_curriculum.retrieval.text import tokenize


class BM25Index:
    def __init__(self, collection: Dict[str, str]) -> None:
        self.collection = collection
        self.doc_ids = list(collection.keys())
        self.doc_lens: Dict[str, int] = {}
        self.avg_doc_len = 0.0
        self.inverted: Dict[str, List[Tuple[str, int]]] = defaultdict(list)
        self.df: Dict[str, int] = {}
        self._build()

    def _build(self) -> None:
        total_len = 0
        for pid, text in self.collection.items():
            tf = Counter(tokenize(text))
            doc_len = sum(tf.values())
            self.doc_lens[pid] = doc_len
            total_len += doc_len

            for term, count in tf.items():
                self.inverted[term].append((pid, count))

        self.df = {term: len(postings) for term, postings in self.inverted.items()}
        self.avg_doc_len = total_len / max(1, len(self.collection))

    def retrieve(
        self,
        query: str,
        topk: int,
        k1: float,
        b: float,
    ) -> List[Tuple[str, float]]:
        q_terms = tokenize(query)
        if not q_terms:
            return []

        scores: Dict[str, float] = defaultdict(float)
        n_docs = len(self.collection)

        for term in q_terms:
            postings = self.inverted.get(term)
            if not postings:
                continue
            df = self.df[term]
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            for pid, tf in postings:
                dl = self.doc_lens[pid]
                denom = tf + k1 * (1 - b + b * dl / max(self.avg_doc_len, 1e-9))
                term_score = idf * ((tf * (k1 + 1)) / max(denom, 1e-9))
                scores[pid] += term_score

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return ranked[:topk]

    def batch_retrieve(
        self,
        queries: Dict[str, str],
        topk: int,
        k1: float,
        b: float,
    ) -> Dict[str, List[Tuple[str, float]]]:
        return {qid: self.retrieve(qtext, topk=topk, k1=k1, b=b) for qid, qtext in queries.items()}


def tune_bm25(
    index: BM25Index,
    queries: Dict[str, str],
    qrels: Dict[str, Dict[str, int]],
    k1_values: Iterable[float],
    b_values: Iterable[float],
    scorer,
) -> Dict[str, float]:
    best = {"k1": None, "b": None, "score": -1.0}
    for k1 in k1_values:
        for b in b_values:
            runs = index.batch_retrieve(queries, topk=10, k1=float(k1), b=float(b))
            metrics = scorer(runs, qrels)
            mrr = metrics["mrr@10"]
            if mrr > best["score"]:
                best = {"k1": float(k1), "b": float(b), "score": float(mrr)}
    return best
