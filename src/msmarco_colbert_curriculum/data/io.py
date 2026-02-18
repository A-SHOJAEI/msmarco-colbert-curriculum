"""I/O helpers for reading MS MARCO TSV-formatted data files."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple


def load_collection(path: str | Path) -> Dict[str, str]:
    """Load passage collection from TSV: pid \\t passage_text."""
    collection: Dict[str, str] = {}
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t", 1)
            if len(parts) == 2:
                collection[parts[0]] = parts[1]
    return collection


def load_queries(path: str | Path) -> Dict[str, str]:
    """Load queries from TSV: qid \\t query_text."""
    queries: Dict[str, str] = {}
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t", 1)
            if len(parts) == 2:
                queries[parts[0]] = parts[1]
    return queries


def load_qrels(path: str | Path) -> Dict[str, Dict[str, int]]:
    """Load qrels from TSV: qid \\t 0 \\t pid \\t relevance."""
    qrels: Dict[str, Dict[str, int]] = {}
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 4:
                qid, _, pid, rel = parts[0], parts[1], parts[2], int(parts[3])
                qrels.setdefault(qid, {})[pid] = rel
            elif len(parts) == 3:
                # Some qrels use space-separated format: qid pid rel
                qid, pid, rel = parts[0], parts[1], int(parts[2])
                qrels.setdefault(qid, {})[pid] = rel
    return qrels


def load_triples(path: str | Path) -> List[Tuple[str, str, str]]:
    """Load training triples from TSV: qid \\t pos_pid \\t neg_pid."""
    triples: List[Tuple[str, str, str]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 3:
                triples.append((parts[0], parts[1], parts[2]))
    return triples
