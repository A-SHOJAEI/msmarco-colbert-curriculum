"""ColBERT-style neural retriever with BERT-base encoder.

Implements late-interaction scoring (ColBERT MaxSim) and mean-pooling
(DPR-style single-vector) using a shared BERT-base-uncased backbone with
a learned linear projection to the embedding dimension.
"""
from __future__ import annotations

import logging
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from msmarco_colbert_curriculum.retrieval.bm25 import BM25Index
from msmarco_colbert_curriculum.utils.files import ensure_dir

logger = logging.getLogger(__name__)

BERT_MODEL_NAME = "bert-base-uncased"


@dataclass
class CheckpointBundle:
    model: "ColBERTRetriever"
    tokenizer: AutoTokenizer
    scoring: str
    max_query_len: int
    max_passage_len: int


def select_device(device_name: str) -> torch.device:
    if device_name == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class ColBERTRetriever(nn.Module):
    """ColBERT-style retriever built on BERT-base-uncased.

    The encoder produces per-token embeddings projected to `embedding_dim`
    dimensions. Scoring supports two modes:
      - late_interaction: ColBERT MaxSim (max over passage tokens per query
        token, then sum over query tokens).
      - mean_pooling: single-vector cosine similarity (DPR-style).
    """

    def __init__(
        self,
        embedding_dim: int = 128,
        bert_model_name: str = BERT_MODEL_NAME,
    ) -> None:
        super().__init__()
        self.bert = AutoModel.from_pretrained(bert_model_name)
        hidden_size = self.bert.config.hidden_size  # 768 for bert-base
        self.proj = nn.Linear(hidden_size, embedding_dim, bias=False)
        self.embedding_dim = embedding_dim

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Encode token IDs to projected, L2-normalized embeddings.

        Returns:
            Tensor of shape (batch, seq_len, embedding_dim), L2-normalized.
        """
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        hidden = outputs.last_hidden_state  # (B, L, 768)
        projected = self.proj(hidden)        # (B, L, D)
        return F.normalize(projected, p=2, dim=-1)

    def score(
        self,
        q_ids: torch.Tensor,
        q_mask: torch.Tensor,
        p_ids: torch.Tensor,
        p_mask: torch.Tensor,
        scoring: str,
    ) -> torch.Tensor:
        """Compute relevance scores for query-passage pairs.

        Args:
            q_ids: (B, Lq) query token IDs
            q_mask: (B, Lq) query attention mask
            p_ids: (B, Lp) passage token IDs
            p_mask: (B, Lp) passage attention mask
            scoring: 'late_interaction' or 'mean_pooling'

        Returns:
            (B,) scores
        """
        q_emb = self.encode(q_ids, q_mask)  # (B, Lq, D)
        p_emb = self.encode(p_ids, p_mask)  # (B, Lp, D)

        if scoring == "late_interaction":
            # ColBERT MaxSim: for each query token, max similarity over
            # passage tokens, then sum over query tokens
            sim = torch.einsum("bqd,bpd->bqp", q_emb, p_emb)  # (B, Lq, Lp)
            sim = sim.masked_fill(~p_mask.unsqueeze(1).bool(), float("-inf"))
            max_sim = sim.max(dim=2).values  # (B, Lq)
            max_sim = torch.where(q_mask.bool(), max_sim, torch.zeros_like(max_sim))
            return max_sim.sum(dim=1)  # (B,)

        if scoring == "mean_pooling":
            q_mask_f = q_mask.unsqueeze(-1).float()  # (B, Lq, 1)
            p_mask_f = p_mask.unsqueeze(-1).float()
            q_vec = (q_emb * q_mask_f).sum(dim=1) / q_mask_f.sum(dim=1).clamp(min=1)
            p_vec = (p_emb * p_mask_f).sum(dim=1) / p_mask_f.sum(dim=1).clamp(min=1)
            return F.cosine_similarity(q_vec, p_vec)

        raise ValueError(f"Unsupported scoring mode: {scoring}")


class TripleDataset(torch.utils.data.Dataset):
    """Dataset of (query, positive, negative) triples with tokenized inputs."""

    def __init__(
        self,
        triples: Sequence[Tuple[str, str, str]],
        queries: Dict[str, str],
        passages: Dict[str, str],
        tokenizer: AutoTokenizer,
        max_query_len: int,
        max_passage_len: int,
    ) -> None:
        self.triples = list(triples)
        self.queries = queries
        self.passages = passages
        self.tokenizer = tokenizer
        self.max_query_len = max_query_len
        self.max_passage_len = max_passage_len

    def __len__(self) -> int:
        return len(self.triples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        qid, pos_pid, neg_pid = self.triples[idx]

        q_enc = self.tokenizer(
            self.queries[qid],
            max_length=self.max_query_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        pos_enc = self.tokenizer(
            self.passages[pos_pid],
            max_length=self.max_passage_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        neg_enc = self.tokenizer(
            self.passages[neg_pid],
            max_length=self.max_passage_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        return {
            "q_ids": q_enc["input_ids"].squeeze(0),
            "q_mask": q_enc["attention_mask"].squeeze(0),
            "pos_ids": pos_enc["input_ids"].squeeze(0),
            "pos_mask": pos_enc["attention_mask"].squeeze(0),
            "neg_ids": neg_enc["input_ids"].squeeze(0),
            "neg_mask": neg_enc["attention_mask"].squeeze(0),
        }


def _filter_triples(
    triples: Sequence[Tuple[str, str, str]],
    queries: Dict[str, str],
    passages: Dict[str, str],
) -> List[Tuple[str, str, str]]:
    """Keep only triples where query and both passages exist."""
    kept: List[Tuple[str, str, str]] = []
    for qid, pos, neg in triples:
        if qid in queries and pos in passages and neg in passages and pos != neg:
            kept.append((qid, pos, neg))
    if not kept:
        raise ValueError("No valid triples left after filtering unknown IDs")
    return kept


@torch.no_grad()
def _pick_uncertain_negative(
    model: ColBERTRetriever,
    scoring: str,
    device: torch.device,
    tokenizer: AutoTokenizer,
    query_text: str,
    pos_text: str,
    candidate_texts: List[str],
    max_query_len: int,
    max_passage_len: int,
) -> int:
    """Select the candidate negative closest in score to the positive passage.

    This implements uncertainty-aware hard negative mining: among BM25-retrieved
    candidates, pick the one whose model score is closest to the positive score
    (i.e., the most uncertain/hardest negative).
    """
    model.eval()

    q_enc = tokenizer(
        query_text, max_length=max_query_len, padding="max_length",
        truncation=True, return_tensors="pt",
    )
    q_ids = q_enc["input_ids"].to(device)
    q_mask = q_enc["attention_mask"].to(device)

    pos_enc = tokenizer(
        pos_text, max_length=max_passage_len, padding="max_length",
        truncation=True, return_tensors="pt",
    )
    pos_score = model.score(
        q_ids, q_mask,
        pos_enc["input_ids"].to(device), pos_enc["attention_mask"].to(device),
        scoring=scoring,
    ).item()

    # Score all candidates in a batch
    cand_enc = tokenizer(
        candidate_texts, max_length=max_passage_len, padding="max_length",
        truncation=True, return_tensors="pt",
    )
    n_cand = len(candidate_texts)
    q_ids_rep = q_ids.repeat(n_cand, 1)
    q_mask_rep = q_mask.repeat(n_cand, 1)

    cand_scores = model.score(
        q_ids_rep, q_mask_rep,
        cand_enc["input_ids"].to(device), cand_enc["attention_mask"].to(device),
        scoring=scoring,
    )
    distances = torch.abs(cand_scores - pos_score)
    return int(torch.argmin(distances).item())


def _refresh_curriculum_negatives(
    triples: List[Tuple[str, str, str]],
    model: ColBERTRetriever,
    scoring: str,
    device: torch.device,
    tokenizer: AutoTokenizer,
    queries: Dict[str, str],
    passages: Dict[str, str],
    bm25: BM25Index,
    bm25_k1: float,
    bm25_b: float,
    pool_size: int,
    refresh_fraction: float,
    max_query_len: int,
    max_passage_len: int,
    seed: int,
) -> List[Tuple[str, str, str]]:
    """Refresh a fraction of training triples with uncertainty-mined negatives.

    For each selected triple, retrieve BM25 candidates and pick the one whose
    model score is closest to the positive (hardest uncertain negative).
    """
    rng = random.Random(seed)
    if refresh_fraction <= 0:
        return triples

    updated = list(triples)
    n_refresh = max(1, int(len(updated) * refresh_fraction))
    idxs = rng.sample(range(len(updated)), min(n_refresh, len(updated)))

    for i in idxs:
        qid, pos_pid, _ = updated[i]
        query_text = queries[qid]

        candidates = bm25.retrieve(query_text, topk=pool_size * 2, k1=bm25_k1, b=bm25_b)
        candidate_pids = [pid for pid, _ in candidates if pid != pos_pid and pid in passages][:pool_size]
        if not candidate_pids:
            continue

        candidate_texts = [passages[pid] for pid in candidate_pids]
        choice_idx = _pick_uncertain_negative(
            model=model,
            scoring=scoring,
            device=device,
            tokenizer=tokenizer,
            query_text=query_text,
            pos_text=passages[pos_pid],
            candidate_texts=candidate_texts,
            max_query_len=max_query_len,
            max_passage_len=max_passage_len,
        )
        updated[i] = (qid, pos_pid, candidate_pids[choice_idx])

    return updated


def train_neural_model(
    experiment_id: str,
    scoring: str,
    negative_mode: str,
    collection: Dict[str, str],
    queries_train: Dict[str, str],
    triples: Sequence[Tuple[str, str, str]],
    cfg: Dict,
    bm25: BM25Index,
    bm25_k1: float,
    bm25_b: float,
    device: torch.device,
) -> Dict:
    """Train a ColBERT model with the given experiment configuration.

    Args:
        experiment_id: Name for the experiment (used for checkpoint naming).
        scoring: 'late_interaction' or 'mean_pooling'.
        negative_mode: 'fixed' or 'curriculum'.
        collection: pid -> passage text mapping.
        queries_train: qid -> query text mapping.
        triples: List of (qid, pos_pid, neg_pid) triples.
        cfg: Full config dict.
        bm25: Pre-built BM25 index for curriculum mining.
        bm25_k1, bm25_b: Tuned BM25 parameters.
        device: torch device.

    Returns:
        Training summary dict with checkpoint path, loss history, etc.
    """
    training_cfg = cfg["training"]
    max_query_len = int(training_cfg["max_query_len"])
    max_passage_len = int(training_cfg["max_passage_len"])
    embedding_dim = int(training_cfg["embedding_dim"])

    filtered_triples = _filter_triples(triples, queries_train, collection)
    logger.info(
        "Experiment %s: %d triples after filtering (scoring=%s, negatives=%s)",
        experiment_id, len(filtered_triples), scoring, negative_mode,
    )

    tokenizer = AutoTokenizer.from_pretrained(BERT_MODEL_NAME)
    model = ColBERTRetriever(embedding_dim=embedding_dim, bert_model_name=BERT_MODEL_NAME)
    model.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training_cfg["learning_rate"]),
        weight_decay=float(training_cfg["weight_decay"]),
    )

    batch_size = int(training_cfg["batch_size"])
    num_epochs = int(training_cfg["num_epochs"])
    curriculum_start_epoch = int(training_cfg.get("curriculum_start_epoch", 2))
    refresh_fraction = float(training_cfg.get("curriculum_refresh_fraction", 0.25))
    negative_pool_size = int(training_cfg.get("fixed_negative_pool_size", 64))

    # Gradient accumulation for large effective batch sizes
    accum_steps = int(training_cfg.get("gradient_accumulation_steps", 1))

    epoch_logs = []
    current_triples = list(filtered_triples)

    for epoch in range(1, num_epochs + 1):
        # Curriculum negative refresh
        if negative_mode == "curriculum" and epoch >= curriculum_start_epoch:
            logger.info("Epoch %d: refreshing curriculum negatives (fraction=%.2f)", epoch, refresh_fraction)
            current_triples = _refresh_curriculum_negatives(
                triples=current_triples,
                model=model,
                scoring=scoring,
                device=device,
                tokenizer=tokenizer,
                queries=queries_train,
                passages=collection,
                bm25=bm25,
                bm25_k1=bm25_k1,
                bm25_b=bm25_b,
                pool_size=negative_pool_size,
                refresh_fraction=refresh_fraction,
                max_query_len=max_query_len,
                max_passage_len=max_passage_len,
                seed=int(cfg["seed"]) + epoch,
            )

        dataset = TripleDataset(
            triples=current_triples,
            queries=queries_train,
            passages=collection,
            tokenizer=tokenizer,
            max_query_len=max_query_len,
            max_passage_len=max_passage_len,
        )
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            drop_last=False,
            num_workers=0,
        )

        model.train()
        epoch_loss = 0.0
        n_steps = 0
        optimizer.zero_grad(set_to_none=True)

        for step_idx, batch in enumerate(loader):
            q_ids = batch["q_ids"].to(device)
            q_mask = batch["q_mask"].to(device)
            pos_ids = batch["pos_ids"].to(device)
            pos_mask = batch["pos_mask"].to(device)
            neg_ids = batch["neg_ids"].to(device)
            neg_mask = batch["neg_mask"].to(device)

            pos_scores = model.score(q_ids, q_mask, pos_ids, pos_mask, scoring=scoring)
            neg_scores = model.score(q_ids, q_mask, neg_ids, neg_mask, scoring=scoring)
            loss = -F.logsigmoid(pos_scores - neg_scores).mean()
            loss = loss / accum_steps
            loss.backward()

            if (step_idx + 1) % accum_steps == 0 or (step_idx + 1) == len(loader):
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            epoch_loss += float(loss.item()) * accum_steps
            n_steps += 1

        avg_loss = epoch_loss / max(1, n_steps)
        logger.info("Epoch %d/%d: avg_loss=%.4f, examples=%d", epoch, num_epochs, avg_loss, len(dataset))
        epoch_logs.append({
            "epoch": epoch,
            "avg_loss": avg_loss,
            "num_examples": len(dataset),
        })

    # Save checkpoint
    output_dir = ensure_dir(Path(cfg["_repo_root"]) / training_cfg["output_dir"])
    ckpt_path = output_dir / f"{experiment_id}.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "scoring": scoring,
            "max_query_len": max_query_len,
            "max_passage_len": max_passage_len,
            "embedding_dim": embedding_dim,
            "experiment_id": experiment_id,
            "bert_model_name": BERT_MODEL_NAME,
        },
        ckpt_path,
    )

    return {
        "experiment_id": experiment_id,
        "checkpoint": str(ckpt_path),
        "scoring": scoring,
        "negative_mode": negative_mode,
        "epochs": epoch_logs,
    }


def load_checkpoint(path: str | Path, device: torch.device) -> CheckpointBundle:
    """Load a saved ColBERT checkpoint."""
    payload = torch.load(path, map_location=device, weights_only=False)
    bert_name = payload.get("bert_model_name", BERT_MODEL_NAME)

    model = ColBERTRetriever(
        embedding_dim=int(payload["embedding_dim"]),
        bert_model_name=bert_name,
    )
    model.load_state_dict(payload["state_dict"])
    model.to(device)
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(bert_name)

    return CheckpointBundle(
        model=model,
        tokenizer=tokenizer,
        scoring=payload["scoring"],
        max_query_len=int(payload["max_query_len"]),
        max_passage_len=int(payload["max_passage_len"]),
    )


class NeuralSearcher:
    """Brute-force neural searcher with optional mean-vector ANN shortlisting.

    For late_interaction scoring, uses a two-stage approach:
      1. Mean-pooled vector similarity for candidate shortlisting.
      2. Full MaxSim reranking on the shortlist.

    For mean_pooling scoring, uses a single-stage cosine search.
    """

    def __init__(
        self,
        bundle: CheckpointBundle,
        collection: Dict[str, str],
        device: torch.device,
        ann_candidates: int,
        encode_batch_size: int = 64,
    ) -> None:
        self.bundle = bundle
        self.model = bundle.model
        self.tokenizer = bundle.tokenizer
        self.collection = collection
        self.device = device
        self.ann_candidates = ann_candidates
        self.doc_ids = list(collection.keys())

        # Pre-encode all passages for efficient retrieval
        self.mean_matrix = self._build_mean_matrix(encode_batch_size)

    @torch.no_grad()
    def _build_mean_matrix(self, batch_size: int = 64) -> torch.Tensor:
        """Build mean-pooled passage embeddings for ANN shortlisting."""
        self.model.eval()
        all_vecs = []

        for i in range(0, len(self.doc_ids), batch_size):
            batch_pids = self.doc_ids[i : i + batch_size]
            texts = [self.collection[pid] for pid in batch_pids]
            enc = self.tokenizer(
                texts,
                max_length=self.bundle.max_passage_len,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            ids = enc["input_ids"].to(self.device)
            mask = enc["attention_mask"].to(self.device)

            emb = self.model.encode(ids, mask)  # (B, L, D)
            mask_f = mask.unsqueeze(-1).float()
            vec = (emb * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1)
            vec = F.normalize(vec, p=2, dim=-1)
            all_vecs.append(vec)

        return torch.cat(all_vecs, dim=0)  # (N, D)

    @torch.no_grad()
    def retrieve(self, query: str, topk: int) -> List[Tuple[str, float]]:
        """Retrieve top-k passages for a query."""
        self.model.eval()

        # Encode query as mean vector for ANN
        q_enc = self.tokenizer(
            query,
            max_length=self.bundle.max_query_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        q_ids = q_enc["input_ids"].to(self.device)
        q_mask = q_enc["attention_mask"].to(self.device)

        q_emb = self.model.encode(q_ids, q_mask)  # (1, Lq, D)
        q_mask_f = q_mask.unsqueeze(-1).float()
        q_vec = (q_emb * q_mask_f).sum(dim=1) / q_mask_f.sum(dim=1).clamp(min=1)
        q_vec = F.normalize(q_vec, p=2, dim=-1).squeeze(0)  # (D,)

        ann_scores = torch.matmul(self.mean_matrix, q_vec)  # (N,)

        shortlist_k = min(len(self.doc_ids), max(topk, self.ann_candidates))
        shortlist = torch.topk(ann_scores, k=shortlist_k)

        if self.bundle.scoring == "mean_pooling":
            ranked = [
                (self.doc_ids[int(idx.item())], float(score.item()))
                for score, idx in zip(shortlist.values, shortlist.indices)
            ]
            return ranked[:topk]

        # Late interaction reranking
        shortlist_pids = [self.doc_ids[int(idx.item())] for idx in shortlist.indices]
        shortlist_texts = [self.collection[pid] for pid in shortlist_pids]

        p_enc = self.tokenizer(
            shortlist_texts,
            max_length=self.bundle.max_passage_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        p_ids = p_enc["input_ids"].to(self.device)
        p_mask = p_enc["attention_mask"].to(self.device)

        q_ids_rep = q_ids.repeat(shortlist_k, 1)
        q_mask_rep = q_mask.repeat(shortlist_k, 1)

        rerank_scores = self.model.score(q_ids_rep, q_mask_rep, p_ids, p_mask, scoring="late_interaction")
        reranked = sorted(
            [
                (shortlist_pids[i], float(rerank_scores[i].item()))
                for i in range(shortlist_k)
            ],
            key=lambda x: x[1],
            reverse=True,
        )
        return reranked[:topk]

    def batch_retrieve(self, queries: Dict[str, str], topk: int) -> Dict[str, List[Tuple[str, float]]]:
        return {qid: self.retrieve(qtext, topk=topk) for qid, qtext in queries.items()}
