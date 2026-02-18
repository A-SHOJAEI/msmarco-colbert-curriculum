# ColBERT with Curriculum Learning for MS MARCO Passage Retrieval

This repository implements a ColBERT-style late-interaction retriever with uncertainty-aware hard-negative curriculum learning, evaluated on the MS MARCO Passage Ranking v1 benchmark.

## Research Question

Can uncertainty-aware hard-negative curriculum learning improve ColBERT passage retrieval quality over fixed-negative training on MS MARCO?

## Method

**Architecture**: A `bert-base-uncased` encoder with a learned linear projection to 128-dimensional token embeddings. Scoring uses ColBERT-style late interaction (MaxSim): for each query token, compute the maximum cosine similarity over all passage tokens, then sum over query tokens.

**Curriculum Learning Schedule**: Training starts with fixed negatives from the official MS MARCO triples. After a configurable warm-up period (`curriculum_start_epoch`), a fraction of training triples are refreshed with uncertainty-aware hard negatives:

1. For each selected triple, retrieve BM25 candidates for the query.
2. Score all candidates with the current model.
3. Select the candidate whose score is closest to the positive passage score (the most uncertain/hardest negative).

This progressively increases training difficulty as the model improves.

## Baselines and Ablations

- **BM25 baseline**: Okapi BM25 with grid-tuned `k1` and `b` parameters on the dev set.
- **Vanilla ColBERT**: Same architecture trained with fixed negatives (no curriculum).
- **Ablation -- no curriculum**: Same as vanilla ColBERT (fixed negatives, late interaction). Validates that curriculum is the variable.
- **Ablation -- mean pooling**: Replace late interaction with single-vector mean-pooled cosine similarity (DPR-style), keeping the same encoder. Tests the value of per-token interaction.

## Dataset

[MS MARCO Passage Ranking v1](https://microsoft.github.io/msmarco/): 8.8M passages, 503K training queries with triples, 6,980 dev queries with sparse relevance labels. All data is downloaded from the official Microsoft URLs during the data pipeline step.

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run the full pipeline (download data, train, evaluate, report)
# Uses a dev subset by default for faster iteration
PYTHONPATH=src python -m msmarco_colbert_curriculum.cli all --config configs/smoke.yaml

# Or use Make
make all CONFIG=configs/smoke.yaml
```

### Full MS MARCO Run

```bash
PYTHONPATH=src python -m msmarco_colbert_curriculum.cli all --config configs/full.yaml
```

### Individual Steps

```bash
# Download and process data
PYTHONPATH=src python -m msmarco_colbert_curriculum.cli data --config configs/smoke.yaml

# Train all models
PYTHONPATH=src python -m msmarco_colbert_curriculum.cli train --config configs/smoke.yaml

# Evaluate and compute metrics
PYTHONPATH=src python -m msmarco_colbert_curriculum.cli eval --config configs/smoke.yaml

# Generate report
PYTHONPATH=src python -m msmarco_colbert_curriculum.cli report --config configs/smoke.yaml
```

## Configuration

Two configs are provided:

- `configs/smoke.yaml`: Subset mode (200 dev queries, 10K train triples) for quick development and testing on a single GPU. Runs in minutes.
- `configs/full.yaml`: Full MS MARCO with all 8.8M passages and official train triples. Requires significant compute (GPU with 24GB+ VRAM recommended).

Key training parameters:
- `learning_rate: 3e-6` (standard for BERT fine-tuning)
- `embedding_dim: 128` (ColBERT projection dimension)
- `curriculum_start_epoch: 2` (begin hard-negative mining after warm-up)
- `curriculum_refresh_fraction: 0.25` (fraction of triples refreshed per epoch)

## Project Structure

```
src/msmarco_colbert_curriculum/
  cli.py               # Command-line interface
  config.py            # Configuration loading
  train.py             # Training pipeline
  eval.py              # Evaluation pipeline
  metrics.py           # MRR, nDCG, Recall, significance tests
  report.py            # Report generation
  reporting.py         # Markdown report builder
  experiment_specs.py  # Experiment catalog
  data/
    pipeline.py        # Data download, extraction, subset creation
    io.py              # TSV file I/O
  retrieval/
    neural.py          # ColBERT model (BERT encoder + late interaction)
    bm25.py            # BM25 index and retrieval
    text.py            # Tokenization utilities
  utils/
    files.py           # File I/O helpers
    repro.py           # Reproducibility (seed, deterministic flags)
configs/
  smoke.yaml           # Quick subset config
  full.yaml            # Full MS MARCO config
```

## Evaluation Metrics

- **Primary**: MRR@10 (Mean Reciprocal Rank at 10) on official dev queries
- **Secondary**: nDCG@10, Recall@100, Recall@1000
- **Production**: p50/p95 query latency, queries per second, index size, GPU memory
- **Statistical rigor**: Paired randomization significance test on per-query reciprocal ranks

## Requirements

- Python 3.10+
- PyTorch 2.0+
- Transformers 4.30+
- CUDA-capable GPU recommended (tested on RTX 4090)

## Reproducibility

All experiments use a fixed seed (default: 13) with PyTorch deterministic mode enabled. The exact configuration used for each run is saved in `artifacts/data_manifest.json` and `artifacts/train_summary.json`.

## Limitations

- The neural retriever uses brute-force search with mean-vector shortlisting rather than an optimized ANN index (e.g., FAISS). Latency measurements reflect this.
- The subset config (`smoke.yaml`) evaluates on a small slice of MS MARCO and results should not be compared directly to published leaderboard numbers.
- Curriculum negative mining adds computational overhead proportional to the refresh fraction and BM25 candidate pool size.

## License

This project uses the MS MARCO dataset, which is released under the [MS MARCO Terms of Use](https://microsoft.github.io/msmarco/) for non-commercial research purposes.
