"""Data pipeline for MS MARCO passage retrieval.

Supports two modes:
  - 'full': Downloads and processes the complete MS MARCO passage ranking v1
    dataset from official Microsoft URLs.
  - 'subset': Downloads and processes a configurable subset for faster
    development and testing on limited hardware.

All data is stored in standard TSV format compatible with the rest of the
pipeline.
"""
from __future__ import annotations

import gzip
import hashlib
import logging
import os
import random
import shutil
import tarfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests
from tqdm import tqdm

from msmarco_colbert_curriculum.utils.files import ensure_dir, write_json

logger = logging.getLogger(__name__)

# Official MS MARCO passage ranking v1 URLs
MSMARCO_URLS = {
    "collection": "https://msmarco.z22.web.core.windows.net/msmarcoranking/collection.tar.gz",
    "queries": "https://msmarco.z22.web.core.windows.net/msmarcoranking/queries.tar.gz",
    "qrels_dev": "https://msmarco.z22.web.core.windows.net/msmarcoranking/qrels.dev.tsv",
    "qrels_train": "https://msmarco.z22.web.core.windows.net/msmarcoranking/qrels.train.tsv",
    "triples_train": "https://msmarco.z22.web.core.windows.net/msmarcoranking/triples.train.small.tar.gz",
    "top1000_dev": "https://msmarco.z22.web.core.windows.net/msmarcoranking/top1000.dev.tar.gz",
}


def _download_file(url: str, dest: Path, chunk_size: int = 8192) -> None:
    """Download a file with progress bar, skipping if already exists."""
    if dest.exists():
        logger.info("Already downloaded: %s", dest.name)
        return

    dest.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading %s -> %s", url, dest)

    resp = requests.get(url, stream=True, timeout=300)
    resp.raise_for_status()
    total = int(resp.headers.get("content-length", 0))

    with dest.open("wb") as f, tqdm(
        total=total, unit="B", unit_scale=True, desc=dest.name
    ) as pbar:
        for chunk in resp.iter_content(chunk_size=chunk_size):
            f.write(chunk)
            pbar.update(len(chunk))


def _extract_tar_gz(archive: Path, dest_dir: Path) -> List[str]:
    """Extract a .tar.gz archive safely, returning extracted file names."""
    extracted = []
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar.getmembers():
            # Safety: prevent path traversal
            if member.name.startswith("/") or ".." in member.name:
                continue
            tar.extract(member, path=dest_dir)
            extracted.append(member.name)
    return extracted


def _sha256(path: Path) -> str:
    """Compute SHA-256 of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalize_tsv(src: Path, dest: Path) -> int:
    """Copy TSV file ensuring UTF-8 encoding. Returns line count."""
    count = 0
    with src.open("r", encoding="utf-8", errors="replace") as fin, \
         dest.open("w", encoding="utf-8") as fout:
        for line in fin:
            fout.write(line)
            count += 1
    return count


def _build_subset(
    raw_dir: Path,
    processed_dir: Path,
    num_dev_queries: int = 500,
    num_train_triples: int = 50000,
    seed: int = 13,
) -> Dict[str, Any]:
    """Build a subset of MS MARCO for faster development.

    Selects a fixed number of dev queries and their associated passages,
    plus training triples that reference passages in the subset collection.
    """
    rng = random.Random(seed)
    processed_dir.mkdir(parents=True, exist_ok=True)

    # Load full qrels.dev to select dev queries
    qrels_dev_path = raw_dir / "qrels.dev.tsv"
    dev_qrels: Dict[str, Dict[str, int]] = {}
    with qrels_dev_path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 4:
                qid, pid, rel = parts[0], parts[2], int(parts[3])
                dev_qrels.setdefault(qid, {})[pid] = rel

    # Select subset of dev queries
    all_dev_qids = sorted(dev_qrels.keys())
    subset_qids = set(rng.sample(all_dev_qids, min(num_dev_queries, len(all_dev_qids))))

    # Collect passage IDs needed for selected queries
    needed_pids = set()
    for qid in subset_qids:
        for pid in dev_qrels[qid]:
            needed_pids.add(pid)

    # Load full queries file to get query texts
    queries_all: Dict[str, str] = {}
    queries_path = raw_dir / "queries.dev.tsv"
    if queries_path.exists():
        with queries_path.open("r", encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t", 1)
                if len(parts) == 2:
                    queries_all[parts[0]] = parts[1]

    queries_train_path = raw_dir / "queries.train.tsv"
    queries_train_all: Dict[str, str] = {}
    if queries_train_path.exists():
        with queries_train_path.open("r", encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t", 1)
                if len(parts) == 2:
                    queries_train_all[parts[0]] = parts[1]

    # Load training triples and select subset
    triples_path = raw_dir / "triples.train.small.tsv"
    if not triples_path.exists():
        # Try the ID-based format
        triples_path = raw_dir / "qidpidtriples.train.small.tsv"

    selected_triples: List[Tuple[str, str, str]] = []
    train_qids = set()
    if triples_path.exists():
        logger.info("Loading training triples from %s", triples_path)
        with triples_path.open("r", encoding="utf-8") as f:
            all_triples = []
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) >= 3:
                    all_triples.append((parts[0], parts[1], parts[2]))

        rng.shuffle(all_triples)
        selected_triples = all_triples[:num_train_triples]
        for qid, pos_pid, neg_pid in selected_triples:
            needed_pids.add(pos_pid)
            needed_pids.add(neg_pid)
            train_qids.add(qid)

    # Load relevant passages from collection
    collection_path = raw_dir / "collection.tsv"
    logger.info("Loading collection and filtering %d passages", len(needed_pids))
    subset_collection: Dict[str, str] = {}
    with collection_path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t", 1)
            if len(parts) == 2 and parts[0] in needed_pids:
                subset_collection[parts[0]] = parts[1]

    # Write subset files
    # Collection
    with (processed_dir / "collection.tsv").open("w", encoding="utf-8") as f:
        for pid in sorted(subset_collection.keys(), key=int):
            f.write(f"{pid}\t{subset_collection[pid]}\n")

    # Dev queries
    with (processed_dir / "queries.dev.tsv").open("w", encoding="utf-8") as f:
        for qid in sorted(subset_qids):
            if qid in queries_all:
                f.write(f"{qid}\t{queries_all[qid]}\n")

    # Dev qrels
    with (processed_dir / "qrels.dev.tsv").open("w", encoding="utf-8") as f:
        for qid in sorted(subset_qids):
            for pid, rel in dev_qrels.get(qid, {}).items():
                f.write(f"{qid}\t0\t{pid}\t{rel}\n")

    # Train queries
    with (processed_dir / "queries.train.tsv").open("w", encoding="utf-8") as f:
        for qid in sorted(train_qids):
            if qid in queries_train_all:
                f.write(f"{qid}\t{queries_train_all[qid]}\n")

    # Training triples
    with (processed_dir / "triples.train.tsv").open("w", encoding="utf-8") as f:
        for qid, pos_pid, neg_pid in selected_triples:
            f.write(f"{qid}\t{pos_pid}\t{neg_pid}\n")

    manifest = {
        "mode": "subset",
        "seed": seed,
        "num_dev_queries": len(subset_qids),
        "num_train_triples": len(selected_triples),
        "num_passages": len(subset_collection),
        "num_train_queries": len(train_qids),
    }
    logger.info(
        "Subset built: %d dev queries, %d train triples, %d passages",
        len(subset_qids), len(selected_triples), len(subset_collection),
    )
    return manifest


def _process_full(raw_dir: Path, processed_dir: Path) -> Dict[str, Any]:
    """Process full MS MARCO data into normalized TSV files."""
    processed_dir.mkdir(parents=True, exist_ok=True)

    files_to_normalize = {
        "collection.tsv": raw_dir / "collection.tsv",
        "queries.dev.tsv": raw_dir / "queries.dev.tsv",
        "queries.train.tsv": raw_dir / "queries.train.tsv",
        "qrels.dev.tsv": raw_dir / "qrels.dev.tsv",
        "qrels.train.tsv": raw_dir / "qrels.train.tsv",
    }

    manifest: Dict[str, Any] = {"mode": "full"}
    for dest_name, src_path in files_to_normalize.items():
        if src_path.exists():
            count = _normalize_tsv(src_path, processed_dir / dest_name)
            manifest[dest_name] = {"lines": count}
            logger.info("Normalized %s: %d lines", dest_name, count)

    # Handle triples
    triples_src = raw_dir / "triples.train.small.tsv"
    if not triples_src.exists():
        triples_src = raw_dir / "qidpidtriples.train.small.tsv"
    if triples_src.exists():
        count = _normalize_tsv(triples_src, processed_dir / "triples.train.tsv")
        manifest["triples.train.tsv"] = {"lines": count}

    return manifest


def run_data_pipeline(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Run the data pipeline: download, extract, and process MS MARCO data."""
    repo_root = Path(cfg["_repo_root"])
    raw_dir = ensure_dir(repo_root / cfg["data"]["raw_dir"])
    processed_dir = ensure_dir(repo_root / cfg["data"]["processed_dir"])
    artifacts_dir = ensure_dir(repo_root / cfg["project"]["artifacts_dir"])
    mode = cfg["data"].get("mode", "subset")
    seed = int(cfg.get("seed", 13))

    logger.info("Data pipeline mode: %s", mode)

    # Download files
    downloads = cfg["data"].get("downloads", [])
    if not downloads:
        # Use default URLs
        downloads = [
            {"url": url, "filename": url.rsplit("/", 1)[-1]}
            for url in MSMARCO_URLS.values()
        ]

    for item in downloads:
        url = item["url"]
        filename = item.get("filename", url.rsplit("/", 1)[-1])
        _download_file(url, raw_dir / filename)

    # Extract tar.gz archives
    for archive_path in sorted(raw_dir.glob("*.tar.gz")):
        logger.info("Extracting %s", archive_path.name)
        _extract_tar_gz(archive_path, raw_dir)

    # Process based on mode
    if mode == "full":
        manifest = _process_full(raw_dir, processed_dir)
    else:
        # subset mode (default)
        subset_cfg = cfg["data"].get("subset", {})
        manifest = _build_subset(
            raw_dir=raw_dir,
            processed_dir=processed_dir,
            num_dev_queries=int(subset_cfg.get("num_dev_queries", 500)),
            num_train_triples=int(subset_cfg.get("num_train_triples", 50000)),
            seed=seed,
        )

    write_json(artifacts_dir / "data_manifest.json", manifest)
    return manifest
