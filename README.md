<p align="center">
  <a href="README.md">English</a> | <a href="README.ko.md">한국어</a>
</p>

<h1 align="center">RAG Audit Pipeline</h1>

<p align="center">A diagnostic pipeline that detects, quantifies, and repairs data-quality defects degrading RAG retrieval accuracy.</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+">
  <a href="https://github.com/chaeminyoon/RAG-Audit-Pipeline/actions/workflows/ci.yml"><img src="https://github.com/chaeminyoon/RAG-Audit-Pipeline/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/API%20keys-not%20required-success" alt="API keys not required">
</p>

Degraded RAG retrieval is often caused by corpus defects rather than the embedding model: duplicate chunks crowd the top-k, plausible distractors outrank ground-truth passages, and aggressive deduplication deletes answers altogether. This pipeline turns each failure mode into a measurable check, repairs the corpus, and verifies the effect in an 8-cell before/after ablation.

Design decisions map to two primary RAG failure studies: the seven failure points in [Barnett et al. (CAIN 2024)](https://arxiv.org/abs/2401.05856) and the document taxonomy in [Cuconasu et al. (SIGIR 2024)](https://arxiv.org/abs/2401.14887) (verification notes in [docs/RESEARCH_NOTES.md](docs/RESEARCH_NOTES.md)).

---

## Architecture

```text
Documents (CSV / PDF)
   │
   ▼
[1] Ingest    ─── load + sentence-chunk -> documents
   │
   ▼
[2] Scan      ─── embed · 2-stage dedup (MinHash -> cosine) · quality analysis
   │
   ▼
[3] Clean     ─── drop duplicates / noise, preserve answers
   │
   ▼
[4] Index     ─── vector store + BM25
   │
   ▼
[5] Retrieve  ─── dense · bm25 · hybrid (RRF) · optional cross-encoder rerank
   │
   ▼
[6] Evaluate  ─── 8-cell ablation · NDCG / MRR / recall · bootstrap 95% CI
   │
   ▼
[7] Diagnose  ─── failure classification (FP1 / FP2) · hard-distractor analysis
   │
   ▼
Report (Markdown)
```

**Swappable backends**: `scan`, `index`, `retrieve`, and `rerank` share abstract interfaces (`EmbeddingProvider`, `VectorStore`, `BaseReranker`) defaulting to fully offline local execution (multilingual e5 + NumPy vector store) with optional Cohere and Pinecone backends.

## Key Capabilities & Thresholding Methodology

| Feature | Implementation | Grounding |
|---|---|---|
| **Two-stage deduplication** | MinHash/LSH lexical candidate generation followed by embedding cosine verification (`O(n)` scaling; avoids over-merging template-heavy corpora) | Standard dedup practice |
| **Static + dynamic thresholding** | Model-calibrated defaults (`e5: 0.985`, `Cohere: 0.92`) plus KDE-valley auto-estimation (`--threshold-mode dynamic`) | Own measurements |
| **Hard-distractor attribution** | Per-query tracking of non-answer documents displacing gold passages out of top-k | Power of Noise (SIGIR'24) |
| **Failure classification** | Labels per-query misses as `FP1` (missing content after over-cleaning) or `FP2` (ranking failure) | Seven Failure Points (CAIN'24) |
| **Hybrid retrieval & ablation** | Korean-bigram BM25 + dense RRF fusion across an 8-cell `{original, cleaned} x {dense, hybrid} x {+/-rerank}` grid with bootstrap 95% CIs | Hybrid search literature |
| **Label-verified cleaning** | Measures duplicate precision/recall and gold-document preservation on a controlled eval corpus | Controlled eval set |

### From Static Calibration to Dynamic Thresholding

Fixed duplicate thresholds fail to transfer across embedding models because cosine similarity distributions differ (`e5` clusters higher than `Cohere`, so applying Cohere's `0.92` cutoff to `e5` sweeps unrelated documents into duplicate removal). Beyond per-model calibrated defaults (`0.985` for `e5`), `--threshold-mode dynamic` estimates the cutoff directly from each corpus's candidate-pair cosine distribution:

1. Fits a Gaussian KDE over candidate-pair similarities to locate the valley between near-duplicate and merely-related pairs.
2. Places the cutoff at the deepest valley (`0.977` on the eval corpus, inside the `0.97–0.99` separation gap).
3. Falls back automatically to the calibrated static threshold with an explicit reason when candidate pairs are too sparse (`< 30`), unimodal, or shallow.

![Dynamic threshold estimation](docs/images/dynamic-threshold.svg)

Enable it in CLI runs (`--threshold-mode dynamic`), the Streamlit sidebar (`Dynamic threshold (auto)`), or `.env` (`THRESHOLD_MODE=dynamic`).

## Verified Benchmark Results

Evaluated on the controlled synthetic corpus (`222` docs, `60` queries, local multilingual-e5 embeddings; [reports/benchmark_moderate_two_stage_k10.md](reports/benchmark_moderate_two_stage_k10.md)):

| Metric | Result |
|---|---|
| Corpus pruning | `222 -> 180` docs (`-19%`; `40` duplicates + `2` short fragments) |
| Dedup precision / recall | **0.90 / 1.00** (`0` gold originals deleted) |
| Hybrid NDCG@10 | **0.958** (original `0.948`) |
| Dense NDCG@10 | **0.925** (original `0.924`) |
| Cross-encoder rerank | **0.984** (original) / **0.979** (cleaned) |
| Hybrid lift on code-lookup queries | dense `0.904` -> **hybrid 0.994** |
| Failure-diagnosis check | Miscalibrated cutoff (`0.92`) triggers **`FP1` on 35/60 queries** |

**Interpreting cleaning vs. reranking**: Cross-encoder reranking delivers the largest single retrieval lift (`+0.06 NDCG` over dense base). Deduplication plays a complementary operational role: it shrinks index size by `19%` with zero gold-answer loss while raising hybrid NDCG@10 (`0.948 -> 0.958`), and the `FP1` guard surfaces catastrophic over-cleaning immediately when thresholds are misconfigured.

> The eval corpus tags every passage with document-class labels from the [Power of Noise taxonomy](docs/RESEARCH_NOTES.md) (`gold`, `relevant`, `related`, `irrelevant`, plus injected duplicate/noise defects) via `scripts/generate_eval_dataset.py`, enabling direct attribution of retrieval failures.

## Engineering Findings

Four defects uncovered and resolved while building the evaluation harness:

1. **Cosine scales are not portable across embedding models.** Applying a Cohere-calibrated `0.92` threshold to `e5` flagged 196/222 documents as duplicates (dropping hit rate from `1.0` to `0.17`). Providers now expose model-calibrated defaults (`0.985` for `e5`).
2. **"Keep the longest document" corrupts clean originals.** Perturbed copies with extra whitespace or prefixes are longer than clean originals, causing 15 gold originals to be deleted in favor of noisy copies. Replaced with cleanest-copy selection (fewest typographic artifacts).
3. **Flat NDCG penalizes valid deduplication.** When duplicate copies remain in ground truth, removing redundant copies registers as missed answers (`0.93 -> 0.78`). Added present-answer evaluation and fact-level recall.
4. **Full-set IDCG normalization matters.** Normalizing NDCG only over retrieved documents instead of the full relevant set can score 1/3 relevant hits at rank 1 as `1.0`. The evaluator enforces standard full-set IDCG locked down by unit tests.

## CLI in Action

A single CLI command scans, cleans, runs the 8-cell ablation, and prints label-verified diagnostics (~40s on laptop CPU, no API keys):

![Benchmark run](docs/images/cli-benchmark.svg)

Passing a miscalibrated cutoff (`0.92`) triggers an explicit `FP1` alert showing 35/60 queries lost their answers:

![Failure diagnosis](docs/images/cli-failure-demo.svg)

Each run also writes a shareable Markdown summary under `reports/*.md`:

![Generated report](docs/images/report-preview.svg)

## Install & Quick Start

**No API keys required** (defaults to local `sentence-transformers` + in-memory NumPy store).

```bash
git clone https://github.com/chaeminyoon/RAG-Audit-Pipeline.git
cd RAG-Audit-Pipeline
pip install -r requirements.txt
cp .env.example .env

# Launch Streamlit UI
python -m streamlit run src/main.py

# Or run the CLI ablation benchmark
python scripts/generate_eval_dataset.py
python scripts/benchmark.py --strategy moderate

# Test dynamic KDE threshold estimation
python scripts/benchmark.py --threshold-mode dynamic

# Reproduce FP1 answer-destruction diagnosis with a miscalibrated threshold
python scripts/benchmark.py --duplicate-threshold 0.92 --dedup-method embedding

# Run tests
pytest -q tests/
```

To use optional API backends, set `EMBEDDING_BACKEND=cohere`, `VECTOR_BACKEND=pinecone`, and your API keys in `.env`.

## Project Structure

```text
RAG-Audit-Pipeline/
├── src/
│   ├── main.py                  # Streamlit app
│   ├── embeddings/              # EmbeddingProvider: local(e5) | cohere
│   ├── vectordb/                # VectorStore: local(numpy) | pinecone
│   ├── retrieval/               # BM25 (Korean bigrams) + RRF hybrid
│   ├── scanner/
│   │   ├── scanner.py           # Scan orchestrator
│   │   ├── noise_detector.py    # Duplicate detection (embedding | two_stage | dynamic)
│   │   ├── minhash_dedup.py     # MinHash/LSH candidate generation
│   │   ├── distractor_analyzer.py # Hard distractors + FP1/FP2 classification
│   │   ├── text_analyzer.py     # Text quality checks (6 issue types)
│   │   └── cleaner.py           # Cleaning strategies (3 levels)
│   ├── evaluator/               # Standard NDCG/MRR metrics, reranker, 8-cell comparison
│   ├── evalgen/                 # Controlled eval-set generator
│   └── ingest/                  # CSV/PDF parsers and chunker
├── scripts/
│   ├── generate_eval_dataset.py # Eval-set generator CLI
│   └── benchmark.py             # 8-cell ablation benchmark CLI
├── tests/                       # Pytest regression suite (CI verified)
├── docs/RESEARCH_NOTES.md       # Primary-source verification notes
└── data/eval/                   # Generated locally via scripts/generate_eval_dataset.py (222 docs / 60 queries)
```

## Limitations & Next Steps

- **Synthetic eval corpus**: Enables exact failure attribution, but real scraped corpora add broader noise; validation on public real-world retrieval datasets is the next step.
- **Ground-truth dependency**: Distractor analysis requires labeled queries; query synthesis for unlabeled corpora is not yet implemented.
- **Short-form documents**: Chunk-size sweep benchmarking is deferred until a long-document corpus is added.
- **CLI-only diagnostics**: Distractor and `FP1`/`FP2` breakdown views currently emit in CLI/Markdown reports rather than the Streamlit UI.

## References & License

- Barnett et al., *Seven Failure Points When Engineering a RAG System*, CAIN 2024 ([arXiv:2401.05856](https://arxiv.org/abs/2401.05856))
- Cuconasu et al., *The Power of Noise: Redefining Retrieval for RAG Systems*, SIGIR 2024 ([arXiv:2401.14887](https://arxiv.org/abs/2401.14887))
- Primary-source notes: [docs/RESEARCH_NOTES.md](docs/RESEARCH_NOTES.md) · License: [MIT](LICENSE)
