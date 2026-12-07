"""
Chunk-size sweep benchmark on the 500-document deterministic BEIR SciFact subset.

Evaluates TextChunker (ChunkStrategy.SENTENCE) across chunk sizes {256, 512, 1024}
chars with overlap=64 on degraded vs. cleaned corpora, measuring:
- Recall@10 (parent-document recall within top-10 retrieved chunks)
- MRR@10 (rank of first chunk from a relevant parent document in top-10)
- Chunk count
- Duplicate chunk rate (redundant chunks detected by DataQualityScanner / total chunks)

Usage:
    python scripts/benchmark_chunking.py [--data-dir data/beir/scifact]
        [--n-docs 500] [--n-queries 60] [--seed 42] [--out reports]
"""

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Set, Tuple

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config import get_logger
from scripts.benchmark_beir import (
    bootstrap_ci,
    download_and_extract_scifact,
    inject_realistic_defects,
    load_scifact_subset,
)
from src.evaluator import RAGEvaluator
from src.ingest import ChunkStrategy, TextChunker
from src.ingest.chunker import Document as ChunkDocument
from src.scanner import CleaningStrategy, DataQualityScanner
from src.scanner.noise_detector import NoiseDetector

logger = get_logger("scripts.benchmark_chunking")


def chunk_documents(
    documents: List[Dict],
    chunk_size: int,
    chunk_overlap: int = 64,
) -> List[Dict]:
    """Chunk documents using TextChunker while preserving short docs and parent_id."""
    chunker = TextChunker(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        min_chunk_size=1,
    )
    chunk_records: List[Dict] = []

    short_docs = [d for d in documents if len(d["text"]) <= chunk_size]
    long_docs = [
        ChunkDocument(id=d["id"], text=d["text"], metadata=d.get("metadata", {}))
        for d in documents
        if len(d["text"]) > chunk_size
    ]

    for d in short_docs:
        chunk_records.append({
            "id": f"{d['id']}__chunk_0",
            "text": d["text"],
            "metadata": {
                **d.get("metadata", {}),
                "parent_id": d["id"],
                "chunk_index": 0,
                "total_chunks": 1,
            },
        })

    if long_docs:
        chunked = chunker.chunk(long_docs, strategy=ChunkStrategy.SENTENCE)
        for c in chunked:
            chunk_records.append({
                "id": c.id,
                "text": c.text,
                "metadata": c.metadata,
            })

    return chunk_records


def evaluate_chunked_retrieval(
    evaluator: RAGEvaluator,
    chunks: List[Dict],
    queries: List[Dict],
    namespace: str,
    k: int = 10,
) -> Dict:
    """
    Evaluate dense retrieval over chunks, mapping top-k chunks back to parent_ids.

    Within the top-k chunk budget, measures parent-document Recall@k and MRR@k.
    """
    chunk_to_parent = {
        c["id"]: c.get("metadata", {}).get("parent_id", c["id"])
        for c in chunks
    }

    # Build a synthetic chunk query set only to reuse evaluator's query embedding + store
    recall_vals: List[float] = []
    mrr_vals: List[float] = []

    for q in queries:
        q_emb = evaluator.embedder.embed_query(q["query"])
        hits = evaluator.store.query(query_embedding=q_emb, top_k=k, namespace=namespace)
        relevant_parents: Set[str] = set(q["relevant_doc_ids"])

        seen_parents: List[str] = []
        first_rel_rank = None
        for rank, hit in enumerate(hits[:k], start=1):
            pid = chunk_to_parent.get(hit["id"], hit["id"])
            if pid not in seen_parents:
                seen_parents.append(pid)
            if first_rel_rank is None and pid in relevant_parents:
                first_rel_rank = rank

        hit_parents = set(seen_parents) & relevant_parents
        recall_vals.append(len(hit_parents) / len(relevant_parents) if relevant_parents else 0.0)
        mrr_vals.append(1.0 / first_rel_rank if first_rel_rank is not None else 0.0)

    r_lo, r_hi = bootstrap_ci(recall_vals)
    m_lo, m_hi = bootstrap_ci(mrr_vals)
    return {
        "recall_at_10": {"mean": float(np.mean(recall_vals)), "ci95": [r_lo, r_hi]},
        "mrr_at_10": {"mean": float(np.mean(mrr_vals)), "ci95": [m_lo, m_hi]},
    }


def write_markdown_report(report: Dict, path: str) -> None:
    meta = report["meta"]
    lines = [
        "# Chunk-Size Sweep Benchmark Report",
        "",
        f"Dataset: **{meta['dataset']}** (seed={meta['seed']}, {meta['subset_queries']} test queries, overlap=`{report['chunk_overlap']}` chars)  ·  "
        "Chunker: `TextChunker(strategy=ChunkStrategy.SENTENCE)`",
        "",
        "| Chunk Size | Stage | Chunks | Duplicate Chunks | Dup Rate | Recall@10 (95% CI) | MRR@10 (95% CI) |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in report["sweep"]:
        for stage in ("degraded", "cleaned"):
            s = row[stage]
            rec = s["metrics"]["recall_at_10"]
            mrr = s["metrics"]["mrr_at_10"]
            lines.append(
                f"| {row['chunk_size']} | {stage} | {s['chunk_count']} | {s['duplicate_chunks']} | "
                f"{s['duplicate_chunk_rate']:.1%} | "
                f"{rec['mean']:.3f} [{rec['ci95'][0]:.3f}, {rec['ci95'][1]:.3f}] | "
                f"{mrr['mean']:.3f} [{mrr['ci95'][0]:.3f}, {mrr['ci95'][1]:.3f}] |"
            )

    lines += [
        "",
        "---",
        f"_generated by scripts/benchmark_chunking.py · {os.path.basename(path)}_",
        "",
    ]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/beir/scifact")
    parser.add_argument("--n-docs", type=int, default=500)
    parser.add_argument("--n-queries", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--chunk-sizes", type=int, nargs="+", default=[256, 512, 1024])
    parser.add_argument("--overlap", type=int, default=64)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--out", default="reports")
    args = parser.parse_args()

    t0 = time.time()
    scifact_dir = download_and_extract_scifact(args.data_dir)
    clean_docs, clean_queries, meta = load_scifact_subset(
        str(scifact_dir), n_docs=args.n_docs, n_queries=args.n_queries, seed=args.seed
    )
    deg_docs, _, _ = inject_realistic_defects(clean_docs, clean_queries, seed=args.seed)

    # Map duplicate copies' parent_ids to original gold parent_id for fair parent-doc recall
    # (so retrieving either original or copy chunk counts as finding that parent doc)
    alias_map: Dict[str, str] = {}
    for d in deg_docs:
        did = d["id"]
        if "__exact_dup_" in did:
            alias_map[did] = did.split("__exact_dup_")[0]
        elif "__near_dup_" in did:
            alias_map[did] = did.split("__near_dup_")[0]
        else:
            alias_map[did] = did

    scanner = DataQualityScanner(dedup_method="two_stage", threshold_mode="dynamic")
    evaluator = RAGEvaluator(embedding_provider=scanner.embedder, k=args.k)

    sweep_results = []
    for size in args.chunk_sizes:
        chunks = chunk_documents(deg_docs, chunk_size=size, chunk_overlap=args.overlap)
        for c in chunks:
            raw_parent = c["metadata"].get("parent_id", c["id"])
            c["metadata"]["parent_id"] = alias_map.get(raw_parent, raw_parent)

        scan_res, clean_res = scanner.scan_and_clean(chunks, strategy=CleaningStrategy.MODERATE)
        resolved_th = scan_res.noise_report.resolved_threshold or scanner.noise_detector.threshold
        deg_dup_count = scan_res.noise_report.unique_duplicates
        deg_dup_rate = deg_dup_count / len(chunks) if chunks else 0.0

        id_to_idx = {c["id"]: i for i, c in enumerate(chunks)}
        clean_idx = [id_to_idx[c["id"]] for c in clean_res.cleaned_documents]
        clean_embeddings = scan_res.embeddings[clean_idx]
        # Evaluate residual duplicate chunks at the same resolved threshold for apples-to-apples comparison
        clean_detector = NoiseDetector(
            threshold=resolved_th, method="two_stage", threshold_mode="static"
        )
        clean_noise = clean_detector.detect_duplicates(
            document_ids=[c["id"] for c in clean_res.cleaned_documents],
            embeddings=clean_embeddings,
            texts=[c["text"] for c in clean_res.cleaned_documents],
        )
        clean_dup_count = clean_noise.unique_duplicates
        clean_dup_rate = clean_dup_count / len(clean_res.cleaned_documents) if clean_res.cleaned_documents else 0.0

        ns_deg = f"chunk_{size}_degraded"
        ns_clean = f"chunk_{size}_cleaned"
        evaluator.setup_index(chunks, scan_res.embeddings, namespace=ns_deg)
        evaluator.setup_index(clean_res.cleaned_documents, clean_embeddings, namespace=ns_clean)

        deg_metrics = evaluate_chunked_retrieval(evaluator, chunks, clean_queries, ns_deg, k=args.k)
        clean_metrics = evaluate_chunked_retrieval(
            evaluator, clean_res.cleaned_documents, clean_queries, ns_clean, k=args.k
        )

        print(
            f"[size={size:>4}] degraded: {len(chunks)} chunks (dup={deg_dup_rate:.1%}), "
            f"Recall@10={deg_metrics['recall_at_10']['mean']:.3f}, MRR@10={deg_metrics['mrr_at_10']['mean']:.3f} | "
            f"cleaned: {len(clean_res.cleaned_documents)} chunks (dup={clean_dup_rate:.1%}), "
            f"Recall@10={clean_metrics['recall_at_10']['mean']:.3f}, MRR@10={clean_metrics['mrr_at_10']['mean']:.3f}"
        )

        sweep_results.append({
            "chunk_size": size,
            "resolved_threshold": float(resolved_th),
            "degraded": {
                "chunk_count": len(chunks),
                "duplicate_chunks": deg_dup_count,
                "duplicate_chunk_rate": deg_dup_rate,
                "metrics": deg_metrics,
            },
            "cleaned": {
                "chunk_count": len(clean_res.cleaned_documents),
                "duplicate_chunks": clean_dup_count,
                "duplicate_chunk_rate": clean_dup_rate,
                "removed_chunks": clean_res.removed_count,
                "metrics": clean_metrics,
            },
        })

    report = {
        "meta": meta,
        "chunk_overlap": args.overlap,
        "elapsed_seconds": round(time.time() - t0, 2),
        "sweep": sweep_results,
    }

    os.makedirs(args.out, exist_ok=True)
    json_path = os.path.join(args.out, "benchmark_chunking.json")
    md_path = os.path.join(args.out, "benchmark_chunking.md")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    write_markdown_report(report, md_path)
    print(f"Saved chunking reports: {json_path}, {md_path}")


if __name__ == "__main__":
    main()
