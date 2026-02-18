"""Experiment specifications for ColBERT curriculum learning study."""
from __future__ import annotations

from typing import Dict

MODEL_DESCRIPTION = (
    "ColBERT-style late-interaction retriever built on bert-base-uncased with a "
    "learned linear projection to 128-dim token embeddings. Training uses pairwise "
    "logistic loss on (query, positive, negative) triples. After a warm-up period, "
    "a fraction of negatives are replaced with uncertainty-aware hard negatives "
    "mined via BM25 retrieval and selected by proximity to the positive score."
)

BASELINE_DESCRIPTION = (
    "BM25 baseline with grid-tuned k1 and b parameters on the dev set, plus "
    "vanilla ColBERT trained with fixed negatives from the original triples "
    "(no curriculum hard-negative mining)."
)

ABLATION_DESCRIPTIONS = [
    "Remove uncertainty curriculum (use fixed negative sampling only, same architecture).",
    "Replace late interaction (MaxSim) with single-vector mean pooling (DPR-style cosine).",
]

EXPERIMENT_CATALOG: Dict[str, Dict[str, str]] = {
    "curriculum_colbert": {
        "kind": "method",
        "description": MODEL_DESCRIPTION,
        "negative_mode": "curriculum",
        "scoring": "late_interaction",
    },
    "baseline_bm25": {
        "kind": "baseline",
        "description": "BM25 baseline with grid-tuned k1 and b parameters.",
        "negative_mode": "none",
        "scoring": "bm25",
    },
    "baseline_vanilla_colbert": {
        "kind": "baseline",
        "description": "Vanilla ColBERT with fixed negatives (no curriculum hard-negative mining).",
        "negative_mode": "fixed",
        "scoring": "late_interaction",
    },
    "ablation_no_curriculum_fixed_negatives": {
        "kind": "ablation",
        "description": ABLATION_DESCRIPTIONS[0],
        "negative_mode": "fixed",
        "scoring": "late_interaction",
    },
    "ablation_single_vector_mean_pooling": {
        "kind": "ablation",
        "description": ABLATION_DESCRIPTIONS[1],
        "negative_mode": "fixed",
        "scoring": "mean_pooling",
    },
}
