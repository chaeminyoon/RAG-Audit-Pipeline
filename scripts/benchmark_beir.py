"""
Real-world public dataset validation on a 500-document deterministic BEIR SciFact subset.

Runs two experiments using the local sentence-transformers embedding backend
and DataQualityScanner (with dynamic KDE threshold estimation):

1. Clean Real-Corpus Safety Check:
   Scans and cleans the unmodified 500-document SciFact subset to measure
   false-positive removals and Recall@10 / MRR@10 before vs. after cleaning.

2. Degraded Real-Corpus 2x2 Ablation:
   Injects realistic ingestion defects (exact duplicates, near-duplicates,
   HTML/boilerplate noise, truncated fragments) into the 500-document SciFact
   subset and evaluates {degraded, cleaned} x {dense, dense+rerank} with
   bootstrap 95% confidence intervals.

Usage:
    python scripts/benchmark_beir.py [--data-dir data/beir/scifact]
        [--n-docs 500] [--n-queries 60] [--seed 42] [--out reports]
"""

import argparse
import csv
import json
import os
import random
import re
import ssl
import sys
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config import get_logger
from src.evaluator import RAGEvaluator
from src.scanner import CleaningStrategy, DataQualityScanner
from src.scanner.distractor_analyzer import classify_retrieval_failures

logger = get_logger("scripts.benchmark_beir")

SCIFACT_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"


def bootstrap_ci(values: List[float], n_boot: int = 2000, seed: int = 0) -> Tuple[float, float]:
    """Percentile bootstrap 95% CI of the mean."""
    rng = np.random.RandomState(seed)
    arr = np.array(values, dtype=float)
    means = [arr[rng.randint(0, len(arr), len(arr))].mean() for _ in range(n_boot)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def download_and_extract_scifact(
    data_dir: str = "data/beir/scifact",
    url: str = SCIFACT_URL,
    max_attempts: int = 2,
) -> Path:
    """Download and extract BEIR SciFact into data_dir if not already cached."""
    target = Path(data_dir)
    if (
        (target / "corpus.jsonl").exists()
        and (target / "queries.jsonl").exists()
        and (target / "qrels" / "test.tsv").exists()
    ):
        logger.info(f"Using cached BEIR SciFact at {target}")
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    zip_path = target.parent / "scifact.zip"

    last_err: Exception | None = None
    try:
        import certifi
        ssl_ctx = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        ssl_ctx = ssl.create_default_context()

    for attempt in range(1, max_attempts + 1):
        try:
            logger.info(f"Downloading SciFact (attempt {attempt}/{max_attempts}): {url}")
            with urllib.request.urlopen(url, context=ssl_ctx, timeout=60) as resp, open(
                zip_path, "wb"
            ) as out_f:
                while chunk := resp.read(65536):
                    out_f.write(chunk)
            break
        except Exception as exc:
            last_err = exc
            logger.warning(f"SciFact download attempt {attempt} failed: {exc}")
            if zip_path.exists():
                zip_path.unlink()
    else:
        raise RuntimeError(f"Failed to download {url} after {max_attempts} attempts: {last_err}")

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(target.parent)

    # Handle case where archive extracts directly without top-level 'scifact/'
    if not (target / "corpus.jsonl").exists() and (target.parent / "corpus.jsonl").exists():
        target.mkdir(parents=True, exist_ok=True)
        for item in ["corpus.jsonl", "queries.jsonl", "qrels"]:
            src_item = target.parent / item
            if src_item.exists():
                src_item.rename(target / item)

    if not (target / "corpus.jsonl").exists():
        raise FileNotFoundError(f"Expected corpus.jsonl under {target} after extracting {zip_path}")

    return target


def load_scifact_subset(
    data_dir: str = "data/beir/scifact",
    n_docs: int = 500,
    n_queries: int = 60,
    seed: int = 42,
) -> Tuple[List[Dict], List[Dict], Dict]:
    """
    Build a deterministic 500-document subset of BEIR SciFact.

    Includes all relevant abstracts for the sampled test queries plus
    deterministically sampled distractor abstracts from the remainder of SciFact.
    """
    base = Path(data_dir)
    corpus_map: Dict[str, Dict] = {}
    with open(base / "corpus.jsonl", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            title = (row.get("title") or "").strip()
            body = (row.get("text") or "").strip()
            full_text = f"{title}. {body}".strip() if title else body
            corpus_map[str(row["_id"])] = {
                "id": str(row["_id"]),
                "text": full_text,
                "metadata": {"source": "scifact", "title": title},
            }

    query_map: Dict[str, str] = {}
    with open(base / "queries.jsonl", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            query_map[str(row["_id"])] = row["text"].strip()

    qrels: Dict[str, List[str]] = {}
    with open(base / "qrels" / "test.tsv", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            qid = str(row["query-id"])
            cid = str(row["corpus-id"])
            score = int(float(row["score"]))
            if score > 0 and cid in corpus_map and qid in query_map:
                qrels.setdefault(qid, [])
                if cid not in qrels[qid]:
                    qrels[qid].append(cid)

    rng = random.Random(seed)
    eligible_qids = sorted(qrels.keys())
    rng.shuffle(eligible_qids)
    sampled_qids = eligible_qids[: min(n_queries, len(eligible_qids))]

    required_ids = sorted({cid for qid in sampled_qids for cid in qrels[qid]})
    if len(required_ids) > n_docs:
        raise ValueError(
            f"Sampled {len(sampled_qids)} queries require {len(required_ids)} > {n_docs} docs"
        )

    remaining_pool = sorted(set(corpus_map.keys()) - set(required_ids))
    extra_needed = n_docs - len(required_ids)
    sampled_extra = rng.sample(remaining_pool, extra_needed)

    subset_ids = sorted(set(required_ids) | set(sampled_extra))
    subset_docs = [corpus_map[doc_id] for doc_id in subset_ids]
    subset_id_set = set(subset_ids)

    subset_queries = [
        {
            "query_id": qid,
            "query": query_map[qid],
            "relevant_doc_ids": [cid for cid in qrels[qid] if cid in subset_id_set],
        }
        for qid in sorted(sampled_qids)
    ]

    meta = {
        "dataset": "BEIR SciFact (500-document deterministic subset)",
        "full_corpus_docs": len(corpus_map),
        "full_test_queries": len(eligible_qids),
        "subset_docs": len(subset_docs),
        "subset_queries": len(subset_queries),
        "seed": seed,
    }
    return subset_docs, subset_queries, meta


_HTML_BOILERPLATE = [
    "<div>Terms of Service | Privacy Policy | Cookie Preferences | Accept All Cookies</div>",
    "<nav>Home | Browse Journals | Sign In | Institutional Access | Help Center</nav>",
    "<footer>Copyright 2024 Academic Archive. All rights reserved. Powered by OJS.</footer>",
    "<section class='banner'>Subscribe now for unlimited access to PDF downloads &amp; alerts.</section>",
    "<div class='cookie-modal'>We use cookies to improve site performance and analytics.</div>",
]

_TRUNCATED_FRAGMENTS = [
    "Fig. 1.",
    "et al.",
    "doi:10.",
    "Results:",
    "Table 2",
    "p < 0.05",
    "Methods",
    "Appendix",
    "...",
    "N/A",
]


def _perturb_near_dup(text: str, variant: int) -> str:
    """Apply realistic scraper/OCR artifacts so near-dups remain >0.98 cosine yet corrupted."""
    perturbed = re.sub(r"\.\s+", " .  ", text, count=2)
    if variant % 3 == 0:
        return f"[Cached Copy]  {perturbed}"
    if variant % 3 == 1:
        return f"{perturbed}  | PubMed Record"
    return f"Abstract:  {perturbed} "


def inject_realistic_defects(
    documents: List[Dict],
    queries: List[Dict],
    seed: int = 42,
    n_exact_dup: int = 25,
    n_near_dup: int = 25,
    n_html_noise: int = 20,
    n_truncated: int = 20,
) -> Tuple[List[Dict], List[Dict], Dict[str, str]]:
    """
    Inject deterministic ingestion defects into the real SciFact subset.

    Returns:
        degraded_docs: original 500 docs + injected defects
        degraded_queries: queries with duplicated gold copies added to relevant_doc_ids
        doc_classes: doc_id -> class label
    """
    rng = random.Random(seed)
    doc_by_id = {d["id"]: d for d in documents}
    gold_ids = sorted({rid for q in queries for rid in q["relevant_doc_ids"]})
    other_ids = sorted(set(doc_by_id.keys()) - set(gold_ids))

    # Mix gold and non-gold sources so duplicates actively crowd top-k retrieval
    def _pick_sources(count: int) -> List[str]:
        n_gold = min(len(gold_ids), max(1, count // 2))
        n_other = min(len(other_ids), count - n_gold)
        return rng.sample(gold_ids, n_gold) + rng.sample(other_ids, n_other)

    degraded_docs = [dict(d) for d in documents]
    doc_classes: Dict[str, str] = {d["id"]: "clean_real" for d in documents}
    dup_children: Dict[str, List[str]] = {}

    for i, src_id in enumerate(_pick_sources(n_exact_dup)):
        dup_id = f"{src_id}__exact_dup_{i}"
        degraded_docs.append({
            "id": dup_id,
            "text": doc_by_id[src_id]["text"],
            "metadata": {**doc_by_id[src_id].get("metadata", {}), "defect": "exact_dup"},
        })
        doc_classes[dup_id] = "exact_dup"
        dup_children.setdefault(src_id, []).append(dup_id)

    for i, src_id in enumerate(_pick_sources(n_near_dup)):
        dup_id = f"{src_id}__near_dup_{i}"
        degraded_docs.append({
            "id": dup_id,
            "text": _perturb_near_dup(doc_by_id[src_id]["text"], i),
            "metadata": {**doc_by_id[src_id].get("metadata", {}), "defect": "near_dup"},
        })
        doc_classes[dup_id] = "near_dup"
        dup_children.setdefault(src_id, []).append(dup_id)

    for i in range(n_html_noise):
        nid = f"noise_html_{i:02d}"
        snippet = _HTML_BOILERPLATE[i % len(_HTML_BOILERPLATE)]
        degraded_docs.append({
            "id": nid,
            "text": f"{snippet} [ref={i:02d}]",
            "metadata": {"defect": "html_boilerplate"},
        })
        doc_classes[nid] = "html_boilerplate"

    for i in range(n_truncated):
        tid = f"noise_trunc_{i:02d}"
        frag = _TRUNCATED_FRAGMENTS[i % len(_TRUNCATED_FRAGMENTS)]
        degraded_docs.append({
            "id": tid,
            "text": frag,
            "metadata": {"defect": "truncated_fragment"},
        })
        doc_classes[tid] = "truncated_fragment"

    rng.shuffle(degraded_docs)

    degraded_queries = []
    for q in queries:
        expanded_rel = list(q["relevant_doc_ids"])
        for rid in q["relevant_doc_ids"]:
            expanded_rel.extend(dup_children.get(rid, []))
        degraded_queries.append({**q, "relevant_doc_ids": expanded_rel})

    return degraded_docs, degraded_queries, doc_classes


def _evaluate_cell(
    evaluator: RAGEvaluator,
    queries: List[Dict],
    namespace: str,
    use_rerank: bool,
    k: int,
    rerank_candidates: int,
) -> Dict:
    res = evaluator.evaluate(
        queries=queries,
        namespace=namespace,
        use_rerank=use_rerank,
        retrieval_mode="dense",
        top_k_retrieval=rerank_candidates if use_rerank else k,
    )
    per_query = {
        "ndcg_at_10": [qr.metrics.ndcg_at_k for qr in res.query_results],
        "recall_at_10": [qr.metrics.recall_at_k for qr in res.query_results],
        "mrr_at_10": [qr.metrics.mrr for qr in res.query_results],
        "hit_rate_at_10": [qr.metrics.hit_rate_at_k for qr in res.query_results],
    }
    agg = {}
    for metric_name, vals in per_query.items():
        lo, hi = bootstrap_ci(vals)
        agg[metric_name] = {"mean": float(np.mean(vals)), "ci95": [lo, hi]}
    return {"aggregate": agg, "query_results": res.query_results}


def write_markdown_report(report: Dict, path: str) -> None:
    meta = report["meta"]
    safety = report["safety_check"]
    deg = report["degraded_ablation"]
    res = deg["results"]

    def _fmt(cell: str, metric: str) -> str:
        m = res[cell][metric]
        return f"{m['mean']:.3f} [{m['ci95'][0]:.3f}, {m['ci95'][1]:.3f}]"

    s_before = safety["metrics_before"]
    s_after = safety["metrics_after"]

    lines = [
        "# BEIR SciFact Validation Report (500-Document Deterministic Subset)",
        "",
        f"Dataset: **{meta['dataset']}** (seed={meta['seed']}, sampled from {meta['full_corpus_docs']} SciFact abstracts, {meta['subset_queries']} test queries)  ·  "
        "Backend: local `sentence-transformers` (`intfloat/multilingual-e5-small` + `mmarco-mMiniLMv2` cross-encoder)  ·  "
        "`DataQualityScanner(dedup_method='two_stage', threshold_mode='dynamic')`",
        "",
        "## 1. Clean Real-Corpus Safety Check (Unmodified 500-doc Subset)",
        "",
        f"- **Threshold resolved**: `{safety['threshold']:.3f}` ({'dynamic' if safety['is_dynamic'] else 'static fallback: ' + str(safety['fallback_reason'])})",
        f"- **Corpus count**: `{safety['original_count']} -> {safety['cleaned_count']}` (removed `{safety['removed_count']}` documents; gold false-positive removals: `{safety['gold_false_positives']}`)",
        "",
        "| Stage | Recall@10 (95% CI) | MRR@10 (95% CI) | NDCG@10 (95% CI) |",
        "|---|---|---|---|",
        f"| Unmodified | {s_before['recall_at_10']['mean']:.3f} [{s_before['recall_at_10']['ci95'][0]:.3f}, {s_before['recall_at_10']['ci95'][1]:.3f}] | "
        f"{s_before['mrr_at_10']['mean']:.3f} [{s_before['mrr_at_10']['ci95'][0]:.3f}, {s_before['mrr_at_10']['ci95'][1]:.3f}] | "
        f"{s_before['ndcg_at_10']['mean']:.3f} [{s_before['ndcg_at_10']['ci95'][0]:.3f}, {s_before['ndcg_at_10']['ci95'][1]:.3f}] |",
        f"| After Cleaning | {s_after['recall_at_10']['mean']:.3f} [{s_after['recall_at_10']['ci95'][0]:.3f}, {s_after['recall_at_10']['ci95'][1]:.3f}] | "
        f"{s_after['mrr_at_10']['mean']:.3f} [{s_after['mrr_at_10']['ci95'][0]:.3f}, {s_after['mrr_at_10']['ci95'][1]:.3f}] | "
        f"{s_after['ndcg_at_10']['mean']:.3f} [{s_after['ndcg_at_10']['ci95'][0]:.3f}, {s_after['ndcg_at_10']['ci95'][1]:.3f}] |",
        "",
        "## 2. Degraded Real-Corpus 2x2 Ablation",
        "",
        f"- **Injected defects**: {deg['injected_defects']} (total degraded docs: `{deg['degraded_count']}` -> cleaned `{deg['cleaned_count']}`, removed `{deg['removed_count']}`)",
        f"- **Threshold resolved**: `{deg['threshold']:.3f}` ({'dynamic' if deg['is_dynamic'] else 'static fallback: ' + str(deg['fallback_reason'])})",
        f"- **Removal reasons**: {deg['removal_reasons']}",
        f"- **Dedup precision / recall**: `{deg['dedup_precision']:.3f}` / `{deg['dedup_recall']:.3f}` · **Gold originals preserved**: `{deg['gold_originals_preserved']}` · **FP1 queries**: `{deg['fp1_cleaned']}`",
        "",
        "| Corpus / Retrieval | Recall@10 (95% CI) | MRR@10 (95% CI) | NDCG@10 (95% CI) |",
        "|---|---|---|---|",
        f"| degraded / dense | {_fmt('degraded/dense', 'recall_at_10')} | {_fmt('degraded/dense', 'mrr_at_10')} | {_fmt('degraded/dense', 'ndcg_at_10')} |",
        f"| degraded / dense+rerank | {_fmt('degraded/dense+rerank', 'recall_at_10')} | {_fmt('degraded/dense+rerank', 'mrr_at_10')} | {_fmt('degraded/dense+rerank', 'ndcg_at_10')} |",
        f"| cleaned / dense | {_fmt('cleaned/dense', 'recall_at_10')} | {_fmt('cleaned/dense', 'mrr_at_10')} | {_fmt('cleaned/dense', 'ndcg_at_10')} |",
        f"| cleaned / dense+rerank | {_fmt('cleaned/dense+rerank', 'recall_at_10')} | {_fmt('cleaned/dense+rerank', 'mrr_at_10')} | {_fmt('cleaned/dense+rerank', 'ndcg_at_10')} |",
        "",
        "---",
        f"_generated by scripts/benchmark_beir.py · {os.path.basename(path)}_",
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
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--rerank-candidates", type=int, default=50)
    parser.add_argument("--out", default="reports")
    args = parser.parse_args()

    t0 = time.time()
    scifact_dir = download_and_extract_scifact(args.data_dir)
    docs, queries, meta = load_scifact_subset(
        str(scifact_dir), n_docs=args.n_docs, n_queries=args.n_queries, seed=args.seed
    )
    print(
        f"Loaded {meta['dataset']}: {meta['subset_docs']} docs / "
        f"{meta['subset_queries']} queries (from {meta['full_corpus_docs']} total)"
    )

    scanner = DataQualityScanner(dedup_method="two_stage", threshold_mode="dynamic")
    embedder = scanner.embedder
    evaluator = RAGEvaluator(embedding_provider=embedder, k=args.k)

    # 1) Clean Real-Corpus Safety Check
    clean_scan, clean_res = scanner.scan_and_clean(docs, strategy=CleaningStrategy.MODERATE)
    clean_est = clean_scan.noise_report.threshold_estimate
    gold_ids = {rid for q in queries for rid in q["relevant_doc_ids"]}
    removed_ids = {d["id"] for d in clean_res.removed_documents}
    gold_fp = sorted(gold_ids & removed_ids)

    id_to_idx = {d["id"]: i for i, d in enumerate(docs)}
    after_idx = [id_to_idx[d["id"]] for d in clean_res.cleaned_documents]
    evaluator.setup_index(docs, clean_scan.embeddings, namespace="scifact_clean")
    evaluator.setup_index(
        clean_res.cleaned_documents,
        clean_scan.embeddings[after_idx],
        namespace="scifact_clean_after",
    )

    safety_before = _evaluate_cell(
        evaluator, queries, "scifact_clean", False, args.k, args.rerank_candidates
    )
    clean_after_ids = {d["id"] for d in clean_res.cleaned_documents}
    after_queries = [
        {**q, "relevant_doc_ids": [r for r in q["relevant_doc_ids"] if r in clean_after_ids]}
        for q in queries
    ]
    safety_after = _evaluate_cell(
        evaluator, after_queries, "scifact_clean_after", False, args.k, args.rerank_candidates
    )
    safety_report = {
        "original_count": clean_res.original_count,
        "cleaned_count": clean_res.cleaned_count,
        "removed_count": clean_res.removed_count,
        "removed_ids": sorted(removed_ids),
        "removal_reasons": {k: len(v) for k, v in clean_res.removal_reasons.items()},
        "gold_false_positives": len(gold_fp),
        "gold_false_positive_ids": gold_fp,
        "threshold": float(clean_scan.noise_report.resolved_threshold or 0.0),
        "is_dynamic": bool(clean_est and clean_est.is_dynamic),
        "fallback_reason": clean_est.fallback_reason if clean_est else None,
        "metrics_before": safety_before["aggregate"],
        "metrics_after": safety_after["aggregate"],
    }
    print(
        f"[safety] {clean_res.original_count} -> {clean_res.cleaned_count} "
        f"(removed {clean_res.removed_count}, gold FP={len(gold_fp)}) | "
        f"Recall@10 {safety_before['aggregate']['recall_at_10']['mean']:.3f} -> "
        f"{safety_after['aggregate']['recall_at_10']['mean']:.3f}"
    )

    # 2) Degraded Real-Corpus 2x2 Ablation
    deg_docs, deg_queries, doc_classes = inject_realistic_defects(docs, queries, seed=args.seed)
    deg_scan, deg_clean = scanner.scan_and_clean(deg_docs, strategy=CleaningStrategy.MODERATE)
    deg_est = deg_scan.noise_report.threshold_estimate

    deg_id_to_idx = {d["id"]: i for i, d in enumerate(deg_docs)}
    deg_clean_idx = [deg_id_to_idx[d["id"]] for d in deg_clean.cleaned_documents]
    evaluator.setup_index(deg_docs, deg_scan.embeddings, namespace="scifact_degraded")
    evaluator.setup_index(
        deg_clean.cleaned_documents,
        deg_scan.embeddings[deg_clean_idx],
        namespace="scifact_degraded_cleaned",
    )

    cleaned_id_set = {d["id"] for d in deg_clean.cleaned_documents}
    full_gt = {q["query_id"]: set(q["relevant_doc_ids"]) for q in deg_queries}
    arm_queries = {
        "degraded": deg_queries,
        "cleaned": [
            {**q, "relevant_doc_ids": [r for r in q["relevant_doc_ids"] if r in cleaned_id_set]}
            for q in deg_queries
        ],
    }

    cells = {}
    for arm, ns in [("degraded", "scifact_degraded"), ("cleaned", "scifact_degraded_cleaned")]:
        for rerank in (False, True):
            name = f"{arm}/{'dense+rerank' if rerank else 'dense'}"
            cells[name] = _evaluate_cell(
                evaluator, arm_queries[arm], ns, rerank, args.k, args.rerank_candidates
            )
            a = cells[name]["aggregate"]
            print(
                f"[{name:>22}] Recall@10={a['recall_at_10']['mean']:.3f} | "
                f"MRR@10={a['mrr_at_10']['mean']:.3f} | NDCG@10={a['ndcg_at_10']['mean']:.3f}"
            )

    # Attribution metrics
    dup_removed = set(deg_clean.removal_reasons.get("duplicate", []))
    true_dups = {did for did, cls in doc_classes.items() if cls in ("exact_dup", "near_dup")}
    dedup_precision = len(dup_removed & true_dups) / len(dup_removed) if dup_removed else 0.0
    dedup_recall = len(dup_removed & true_dups) / len(true_dups) if true_dups else 0.0
    gold_preserved = f"{len(gold_ids & cleaned_id_set)}/{len(gold_ids)}"
    fb_cleaned = classify_retrieval_failures(
        cells["cleaned/dense"]["query_results"],
        corpus_doc_ids=cleaned_id_set,
        k=args.k,
        full_ground_truth=full_gt,
    )

    degraded_report = {
        "injected_defects": {
            cls: sum(1 for c in doc_classes.values() if c == cls)
            for cls in ("exact_dup", "near_dup", "html_boilerplate", "truncated_fragment")
        },
        "degraded_count": deg_clean.original_count,
        "cleaned_count": deg_clean.cleaned_count,
        "removed_count": deg_clean.removed_count,
        "removal_reasons": {k: len(v) for k, v in deg_clean.removal_reasons.items()},
        "threshold": float(deg_scan.noise_report.resolved_threshold or 0.0),
        "is_dynamic": bool(deg_est and deg_est.is_dynamic),
        "fallback_reason": deg_est.fallback_reason if deg_est else None,
        "dedup_precision": dedup_precision,
        "dedup_recall": dedup_recall,
        "gold_originals_preserved": gold_preserved,
        "fp1_cleaned": len(fb_cleaned["fp1_missing_content"]),
        "results": {k: v["aggregate"] for k, v in cells.items()},
    }

    report = {
        "meta": meta,
        "elapsed_seconds": round(time.time() - t0, 2),
        "safety_check": safety_report,
        "degraded_ablation": degraded_report,
    }

    os.makedirs(args.out, exist_ok=True)
    json_path = os.path.join(args.out, "benchmark_beir_scifact.json")
    md_path = os.path.join(args.out, "benchmark_beir_scifact.md")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    write_markdown_report(report, md_path)
    print(f"Saved BEIR SciFact reports: {json_path}, {md_path}")


if __name__ == "__main__":
    main()
