"""
Embed Data Quality Scanner - Streamlit Application

A CSE ticket resolution tool for diagnosing and resolving RAG accuracy issues.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from typing import Dict, List, Optional
import io
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import get_settings, setup_logging, get_logger
from src.ingest import PDFParser, CSVLoader, TextChunker, ChunkStrategy
from src.evalgen import QuerySynthesizer
from src.scanner import DataQualityScanner, CleaningStrategy
from src.scanner.distractor_analyzer import DistractorAnalyzer, classify_retrieval_failures
from src.embeddings import get_embedding_provider
from src.evaluator import RAGEvaluator

# Setup logging
setup_logging()
logger = get_logger("main")

# Page configuration
st.set_page_config(
    page_title="Embed Data Quality Scanner",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1E3A5F;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #6B7280;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .metric-value {
        font-size: 2.5rem;
        font-weight: bold;
    }
    .metric-label {
        font-size: 0.9rem;
        opacity: 0.9;
    }
    .improvement-positive {
        color: #10B981;
        font-weight: bold;
    }
    .improvement-negative {
        color: #EF4444;
        font-weight: bold;
    }
    .stProgress > div > div > div > div {
        background-color: #667eea;
    }
</style>
""", unsafe_allow_html=True)


def init_session_state():
    """Initialize session state variables."""
    defaults = {
        "documents": None,
        "ground_truth": None,
        "scan_result": None,
        "cleaned_result": None,
        "comparison_result": None,
        "distractor_report": None,
        "failure_breakdown": None,
        "auto_synthesize_queries": False,
        "synth_n_queries": 20,
        "synth_mode": "heuristic",
        "queries_synthesized": False,
        "current_page": "upload",
        "cohere_connected": False,
        "pinecone_connected": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def render_sidebar():
    """Render sidebar with navigation and settings."""
    with st.sidebar:
        st.markdown("## 🔍 Data Quality Scanner")
        st.markdown("*CSE Ticket Resolution Tool*")
        st.divider()

        # Navigation
        st.markdown("### Navigation")
        pages = {
            "upload": "📤 1. Upload Data",
            "scan": "🔍 2. Quality Scan",
            "benchmark": "📊 3. RAG Benchmark",
            "report": "📄 4. Generate Report",
        }

        for page_id, page_name in pages.items():
            if st.button(page_name, key=f"nav_{page_id}", use_container_width=True):
                st.session_state.current_page = page_id
                st.rerun()

        st.divider()

        # Session info
        st.markdown("### Session Info")
        if st.session_state.documents:
            st.info(f"Documents: {len(st.session_state.documents)}")
        else:
            st.info("No documents loaded")

        if st.session_state.scan_result:
            st.success("Scan: Complete ✓")
        if st.session_state.cleaned_result:
            st.success("Cleaning: Complete ✓")
        if st.session_state.comparison_result:
            st.success("Benchmark: Complete ✓")

        st.divider()

        # Settings
        st.markdown("### Settings")
        # 기본값은 임베딩 모델별 권장 임계값 (유사도 스케일이 모델마다 다름)
        if "recommended_threshold" not in st.session_state:
            st.session_state.recommended_threshold = (
                get_embedding_provider().recommended_duplicate_threshold
            )
        dynamic_threshold = st.checkbox(
            "Dynamic threshold (auto)",
            value=st.session_state.get("dynamic_threshold", False),
            help=(
                "Estimate the duplicate cutoff per scan from the corpus's own "
                "similarity distribution (KDE valley detection). Falls back to "
                "the slider value when the distribution gives no clear signal."
            ),
        )
        st.session_state.dynamic_threshold = dynamic_threshold

        duplicate_threshold = st.slider(
            "Duplicate Threshold" + (" (fallback)" if dynamic_threshold else ""),
            min_value=0.80,
            max_value=0.999,
            value=st.session_state.recommended_threshold,
            step=0.005,
            help=(
                "Cosine similarity threshold for duplicate detection. "
                "Default is calibrated to the active embedding model — "
                "e5-family models need ~0.985, Cohere embed-v3 ~0.92."
            ),
        )
        st.session_state.duplicate_threshold = duplicate_threshold

        cleaning_strategy = st.selectbox(
            "Cleaning Strategy",
            options=["CONSERVATIVE", "MODERATE", "AGGRESSIVE"],
            index=1,
            help="How aggressively to clean the data"
        )
        st.session_state.cleaning_strategy = CleaningStrategy[cleaning_strategy]

        st.divider()

        # Backend Status
        st.markdown("### Backends")
        settings = get_settings()
        st.info(f"Embedding: {settings.EMBEDDING_BACKEND}")
        st.info(f"Vector store: {settings.VECTOR_BACKEND}")
        st.info(f"Rerank: {settings.RERANK_BACKEND}")
        if settings.EMBEDDING_BACKEND == "cohere" and settings.COHERE_API_KEY is None:
            st.error("EMBEDDING_BACKEND=cohere but COHERE_API_KEY is not set")
        if settings.VECTOR_BACKEND == "pinecone" and settings.PINECONE_API_KEY is None:
            st.error("VECTOR_BACKEND=pinecone but PINECONE_API_KEY is not set")


def render_upload_page():
    """Render data upload page."""
    st.markdown('<p class="main-header">📤 Upload Your Data</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">Upload PDF or CSV files containing your document corpus</p>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns([2, 1])

    with col1:
        # File uploader
        uploaded_files = st.file_uploader(
            "Upload documents",
            type=["pdf", "csv"],
            accept_multiple_files=True,
            help="Supported formats: PDF, CSV"
        )

        if uploaded_files:
            st.success(f"Uploaded {len(uploaded_files)} file(s)")

            # Process files
            documents = []
            for file in uploaded_files:
                if file.name.endswith(".pdf"):
                    parser = PDFParser()
                    docs = parser.parse(file, filename=file.name)
                    # 긴 PDF 문서는 문장 경계 기준으로 청킹한다.
                    # 청크 메타데이터에 소스 파일명·부모 문서 id·청크 번호가 유지됨
                    # (Barnett et al. CAIN'24 Table 2: 메타데이터가 검색·추출 개선)
                    chunker = TextChunker()
                    short_docs = [d for d in docs if len(d.text) <= chunker.chunk_size]
                    long_docs = [d for d in docs if len(d.text) > chunker.chunk_size]
                    chunked = chunker.chunk(long_docs, strategy=ChunkStrategy.SENTENCE)
                    for d in short_docs + chunked:
                        documents.append(
                            {"id": d.id, "text": d.text, "metadata": d.metadata}
                        )
                elif file.name.endswith(".csv"):
                    # Show column mapping
                    st.markdown("#### CSV Column Mapping")
                    loader = CSVLoader()
                    columns = loader.get_columns(file)
                    file.seek(0)

                    text_col = st.selectbox("Text Column", columns, key=f"text_{file.name}")
                    id_col = st.selectbox("ID Column (optional)", ["None"] + columns, key=f"id_{file.name}")
                    id_col = None if id_col == "None" else id_col

                    docs = loader.load_documents(file, text_column=text_col, id_column=id_col)
                    documents.extend([{"id": d.id, "text": d.text, "metadata": d.metadata} for d in docs])

            if documents:
                st.session_state.documents = documents
                st.success(f"Loaded {len(documents)} documents")

                # Preview
                with st.expander("Preview Documents"):
                    preview_df = pd.DataFrame([
                        {"ID": d["id"][:30], "Text": d["text"][:200] + "..."}
                        for d in documents[:10]
                    ])
                    st.dataframe(preview_df, use_container_width=True)

    with col2:
        # Ground truth upload
        st.markdown("#### Ground Truth (Optional)")
        st.markdown("Upload for benchmarking")

        gt_file = st.file_uploader(
            "Upload queries CSV",
            type=["csv"],
            help="CSV with 'query' and 'relevant_doc_ids' columns",
            key="gt_upload"
        )

        if gt_file:
            loader = CSVLoader()
            try:
                ground_truth = loader.load_ground_truth(gt_file)
                st.session_state.ground_truth = [
                    {"query_id": g.query_id, "query": g.query, "relevant_doc_ids": g.relevant_doc_ids}
                    for g in ground_truth
                ]
                st.session_state.queries_synthesized = False
                st.success(f"Loaded {len(ground_truth)} queries")
            except Exception as e:
                st.error(f"Error: {e}")

        st.divider()
        auto_synth = st.toggle(
            "Auto-Synthesize Queries (No Ground Truth)",
            value=st.session_state.get("auto_synthesize_queries", False),
            help=(
                "Automatically synthesize factual lookup queries from uploaded "
                "documents when no ground_truth.csv is available."
            ),
        )
        st.session_state.auto_synthesize_queries = auto_synth
        if auto_synth:
            st.session_state.synth_n_queries = st.number_input(
                "Queries to synthesize",
                min_value=5,
                max_value=100,
                value=int(st.session_state.get("synth_n_queries", 20)),
                step=5,
                key="upload_synth_n",
            )
            st.session_state.synth_mode = st.selectbox(
                "Synthesis mode",
                options=["heuristic", "llm"],
                index=0 if st.session_state.get("synth_mode", "heuristic") == "heuristic" else 1,
                key="upload_synth_mode",
            )
            if st.session_state.documents and st.button(
                "Synthesize Queries Now", use_container_width=True
            ):
                synthesized = QuerySynthesizer(
                    mode=st.session_state.synth_mode
                ).synthesize(
                    st.session_state.documents,
                    n_queries=int(st.session_state.synth_n_queries),
                )
                st.session_state.ground_truth = synthesized
                st.session_state.queries_synthesized = True
                st.success(f"Synthesized {len(synthesized)} queries ({st.session_state.synth_mode})")

    # Navigation button
    st.divider()
    if st.session_state.documents:
        if st.button("Proceed to Quality Scan →", type="primary", use_container_width=True):
            st.session_state.current_page = "scan"
            st.rerun()


def render_scan_page():
    """Render quality scan page."""
    st.markdown('<p class="main-header">🔍 Data Quality Analysis</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">Analyzing your documents for duplicates, noise, and quality issues</p>',
        unsafe_allow_html=True
    )

    if not st.session_state.documents:
        st.warning("Please upload documents first")
        return

    # Run scan button
    if st.button("Run Quality Scan", type="primary", use_container_width=True):
        with st.spinner("Scanning documents..."):
            progress_bar = st.progress(0)
            status_text = st.empty()

            def progress_callback(stage: str, progress: float):
                stage_names = {
                    "embedding": "Generating embeddings",
                    "noise_detection": "Detecting duplicates",
                    "text_analysis": "Analyzing text quality",
                    "cleaning": "Cleaning data",
                }
                status_text.text(f"{stage_names.get(stage, stage)}...")
                # Weighted progress across stages
                stage_weights = {"embedding": 0.5, "noise_detection": 0.3, "text_analysis": 0.2}
                base_progress = sum(
                    stage_weights.get(s, 0) for s in stage_weights if s < stage
                )
                total_progress = base_progress + (stage_weights.get(stage, 0.2) * progress)
                progress_bar.progress(min(total_progress, 1.0))

            try:
                scanner = DataQualityScanner(
                    duplicate_threshold=st.session_state.get("duplicate_threshold"),
                    threshold_mode=(
                        "dynamic"
                        if st.session_state.get("dynamic_threshold")
                        else "static"
                    ),
                )
                scan_result, cleaned_result = scanner.scan_and_clean(
                    documents=st.session_state.documents,
                    strategy=st.session_state.get("cleaning_strategy", CleaningStrategy.MODERATE),
                    progress_callback=progress_callback,
                )
                st.session_state.scan_result = scan_result
                st.session_state.cleaned_result = cleaned_result
                progress_bar.progress(1.0)
                status_text.text("Scan complete!")
                st.success("Quality scan completed successfully!")
                st.rerun()
            except Exception as e:
                st.error(f"Scan failed: {e}")
                logger.exception("Scan failed")

    # Display results if available
    if st.session_state.scan_result:
        scan_result = st.session_state.scan_result
        cleaned_result = st.session_state.cleaned_result

        # Metrics row
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric(
                "Quality Score",
                f"{scan_result.overall_quality_score:.0%}",
                help="Overall data quality score"
            )
        with col2:
            st.metric(
                "Total Documents",
                scan_result.total_documents,
            )
        with col3:
            st.metric(
                "Duplicates Found",
                scan_result.noise_report.unique_duplicates,
                f"-{scan_result.noise_report.duplicate_percentage:.1f}%"
            )
        with col4:
            st.metric(
                "Quality Issues",
                scan_result.text_analysis.total_issues,
            )

        estimate = scan_result.noise_report.threshold_estimate
        if scan_result.noise_report.resolved_threshold is not None:
            if estimate is not None and estimate.is_dynamic:
                st.caption(
                    f"Duplicate threshold: {estimate.threshold:.3f} — estimated "
                    f"dynamically from {estimate.n_pairs} candidate pairs "
                    f"(valley depth={estimate.separation:.2f})"
                )
            elif estimate is not None:
                st.caption(
                    f"Duplicate threshold: {estimate.threshold:.3f} — static "
                    f"fallback ({estimate.fallback_reason})"
                )
            else:
                st.caption(
                    "Duplicate threshold: "
                    f"{scan_result.noise_report.resolved_threshold:.3f} (static)"
                )

        st.divider()

        # Charts row
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### Issue Breakdown")
            issues = scan_result.issues_breakdown
            if issues:
                fig = px.pie(
                    names=list(issues.keys()),
                    values=list(issues.values()),
                    color_discrete_sequence=px.colors.qualitative.Set2,
                )
                fig.update_layout(margin=dict(l=20, r=20, t=30, b=20))
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No issues detected!")

        with col2:
            st.markdown("#### Document Length Distribution")
            length_data = scan_result.text_analysis.length_distribution
            fig = px.bar(
                x=list(length_data.keys()),
                y=list(length_data.values()),
                labels={"x": "Length Category", "y": "Count"},
                color_discrete_sequence=["#667eea"],
            )
            fig.update_layout(margin=dict(l=20, r=20, t=30, b=20))
            st.plotly_chart(fig, use_container_width=True)

        # Similarity heatmap
        st.markdown("#### Similarity Heatmap")
        st.caption("Red areas indicate potential duplicates (high similarity)")

        heatmap_data = scan_result.noise_report.similarity_matrix
        if heatmap_data is None:
            st.info("Similarity heatmap is skipped for large corpora (two-stage dedup).")
        else:
            # Subsample for display
            max_display = 50
            if len(heatmap_data) > max_display:
                indices = np.linspace(0, len(heatmap_data) - 1, max_display, dtype=int)
                display_matrix = heatmap_data[np.ix_(indices, indices)]
            else:
                display_matrix = heatmap_data

            fig = px.imshow(
                display_matrix,
                color_continuous_scale="RdBu_r",
                zmin=0,
                zmax=1,
            )
            fig.update_layout(
                margin=dict(l=20, r=20, t=30, b=20),
                height=400,
            )
            st.plotly_chart(fig, use_container_width=True)

        # Cleaning summary
        if cleaned_result:
            st.divider()
            st.markdown("#### Cleaning Summary")

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Original", cleaned_result.original_count)
            with col2:
                st.metric("Cleaned", cleaned_result.cleaned_count)
            with col3:
                st.metric(
                    "Removed",
                    cleaned_result.removed_count,
                    f"-{cleaned_result.removal_percentage:.1f}%"
                )

            if cleaned_result.removal_reasons:
                with st.expander("Removal Breakdown"):
                    for reason, doc_ids in cleaned_result.removal_reasons.items():
                        st.write(f"**{reason}**: {len(doc_ids)} documents")

        # Navigation
        st.divider()
        col1, col2 = st.columns(2)
        with col1:
            if st.button("← Back to Upload", use_container_width=True):
                st.session_state.current_page = "upload"
                st.rerun()
        with col2:
            if st.session_state.ground_truth or st.session_state.get("auto_synthesize_queries"):
                if st.button("Proceed to Benchmark →", type="primary", use_container_width=True):
                    st.session_state.current_page = "benchmark"
                    st.rerun()
            else:
                if st.button("Auto-Synthesize Queries & Proceed →", use_container_width=True):
                    st.session_state.auto_synthesize_queries = True
                    st.session_state.current_page = "benchmark"
                    st.rerun()


def render_benchmark_page():
    """Render RAG benchmark page."""
    st.markdown('<p class="main-header">📊 RAG Performance Benchmark</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">Comparing retrieval performance before and after data cleaning</p>',
        unsafe_allow_html=True
    )

    if not st.session_state.scan_result:
        st.warning("Please run quality scan first")
        return

    auto_synth = st.toggle(
        "Auto-Synthesize Queries (No Ground Truth)",
        value=st.session_state.get("auto_synthesize_queries", False),
        key="benchmark_auto_synth",
        help="Synthesize factual evaluation queries directly from your uploaded corpus.",
    )
    st.session_state.auto_synthesize_queries = auto_synth

    if auto_synth:
        c1, c2 = st.columns(2)
        with c1:
            st.session_state.synth_n_queries = st.number_input(
                "Queries to synthesize",
                min_value=5,
                max_value=100,
                value=int(st.session_state.get("synth_n_queries", 20)),
                step=5,
                key="bench_synth_n",
            )
        with c2:
            st.session_state.synth_mode = st.selectbox(
                "Synthesis mode",
                options=["heuristic", "llm"],
                index=0 if st.session_state.get("synth_mode", "heuristic") == "heuristic" else 1,
                key="bench_synth_mode",
            )

    if not st.session_state.ground_truth and not auto_synth:
        st.warning(
            "No ground truth CSV loaded. Enable 'Auto-Synthesize Queries (No Ground Truth)' "
            "above or upload ground_truth.csv on the Upload page."
        )
        return

    if st.session_state.get("queries_synthesized") and st.session_state.ground_truth:
        st.info(
            f"Using {len(st.session_state.ground_truth)} auto-synthesized queries "
            f"(mode={st.session_state.get('synth_mode', 'heuristic')})"
        )

    # Run benchmark button
    if st.button("Run Benchmark", type="primary", use_container_width=True):
        with st.spinner("Running benchmark..."):
            progress_bar = st.progress(0)
            status_text = st.empty()

            def progress_callback(stage: str, progress: float):
                stage_names = {
                    "indexing_original": "Indexing original data",
                    "indexing_cleaned": "Indexing cleaned data",
                    "evaluating_original": "Evaluating original",
                    "evaluating_cleaned": "Evaluating cleaned",
                    "evaluating_rerank": "Evaluating with rerank",
                }
                status_text.text(f"{stage_names.get(stage, stage)}...")
                stages = list(stage_names.keys())
                if stage in stages:
                    base = stages.index(stage) / len(stages)
                    progress_bar.progress(base + (progress / len(stages)))

            try:
                scan_result = st.session_state.scan_result
                cleaned_result = st.session_state.cleaned_result

                if auto_synth or not st.session_state.ground_truth:
                    status_text.text("Synthesizing evaluation queries...")
                    st.session_state.ground_truth = QuerySynthesizer(
                        mode=st.session_state.get("synth_mode", "heuristic")
                    ).synthesize(
                        st.session_state.documents,
                        n_queries=int(st.session_state.get("synth_n_queries", 20)),
                    )
                    st.session_state.queries_synthesized = True

                queries = st.session_state.ground_truth
                if not queries:
                    st.error("No valid queries available for evaluation (corpus documents may be too short).")
                    return

                # Re-embed cleaned documents with the configured backend
                embedder = get_embedding_provider()
                cleaned_texts = [d["text"] for d in cleaned_result.cleaned_documents]
                cleaned_embeddings = embedder.embed_documents(cleaned_texts)

                evaluator = RAGEvaluator()
                comparison = evaluator.compare(
                    queries=queries,
                    original_documents=st.session_state.documents,
                    original_embeddings=scan_result.embeddings,
                    cleaned_documents=cleaned_result.cleaned_documents,
                    cleaned_embeddings=cleaned_embeddings,
                    progress_callback=progress_callback,
                )

                # Hard-distractor & FP1/FP2 failure attribution
                analyzer = DistractorAnalyzer(evaluator, k=evaluator.k)
                distractor_report = analyzer.analyze(queries, namespace="original")
                orig_eval = evaluator.evaluate(queries=queries, namespace="original", use_rerank=False)
                clean_eval = evaluator.evaluate(queries=queries, namespace="cleaned", use_rerank=False)
                full_gt = {q["query_id"]: set(q["relevant_doc_ids"]) for q in queries}
                failure_breakdown = {
                    "original": {
                        k: len(v)
                        for k, v in classify_retrieval_failures(
                            orig_eval.query_results,
                            corpus_doc_ids={d["id"] for d in st.session_state.documents},
                            k=evaluator.k,
                            full_ground_truth=full_gt,
                        ).items()
                    },
                    "cleaned": {
                        k: len(v)
                        for k, v in classify_retrieval_failures(
                            clean_eval.query_results,
                            corpus_doc_ids={d["id"] for d in cleaned_result.cleaned_documents},
                            k=evaluator.k,
                            full_ground_truth=full_gt,
                        ).items()
                    },
                }

                st.session_state.comparison_result = comparison
                st.session_state.distractor_report = distractor_report
                st.session_state.failure_breakdown = failure_breakdown
                progress_bar.progress(1.0)
                status_text.text("Benchmark complete!")
                st.success("Benchmark completed successfully!")
                st.rerun()
            except Exception as e:
                st.error(f"Benchmark failed: {e}")
                logger.exception("Benchmark failed")

    # Display results if available
    if st.session_state.comparison_result:
        comparison = st.session_state.comparison_result

        # Main metrics comparison
        st.markdown("#### Performance Comparison")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("**Original**")
            st.metric(
                f"NDCG@{comparison.original_metrics.k}",
                f"{comparison.original_metrics.ndcg_at_k:.2%}"
            )
            st.metric(
                f"Hit Rate@{comparison.original_metrics.k}",
                f"{comparison.original_metrics.hit_rate_at_k:.2%}"
            )

        with col2:
            st.markdown("**Cleaned**")
            ndcg_delta = comparison.improvement.get("ndcg_improvement", 0)
            hr_delta = comparison.improvement.get("hit_rate_improvement", 0)
            st.metric(
                f"NDCG@{comparison.cleaned_metrics.k}",
                f"{comparison.cleaned_metrics.ndcg_at_k:.2%}",
                f"+{ndcg_delta:.1f}%"
            )
            st.metric(
                f"Hit Rate@{comparison.cleaned_metrics.k}",
                f"{comparison.cleaned_metrics.hit_rate_at_k:.2%}",
                f"+{hr_delta:.1f}%"
            )

        with col3:
            if comparison.cleaned_with_rerank_metrics:
                st.markdown("**Cleaned + Rerank**")
                rerank_improvement = comparison.improvement.get("ndcg_rerank_improvement", 0)
                st.metric(
                    f"NDCG@{comparison.cleaned_with_rerank_metrics.k}",
                    f"{comparison.cleaned_with_rerank_metrics.ndcg_at_k:.2%}",
                    f"+{rerank_improvement:.1f}%"
                )
                st.metric(
                    f"Hit Rate@{comparison.cleaned_with_rerank_metrics.k}",
                    f"{comparison.cleaned_with_rerank_metrics.hit_rate_at_k:.2%}"
                )

        st.divider()

        # Bar chart comparison
        st.markdown("#### NDCG Comparison")

        metrics_data = {
            "Configuration": ["Original", "Cleaned", "Cleaned + Rerank"],
            "NDCG@10": [
                comparison.original_metrics.ndcg_at_k,
                comparison.cleaned_metrics.ndcg_at_k,
                comparison.cleaned_with_rerank_metrics.ndcg_at_k if comparison.cleaned_with_rerank_metrics else 0,
            ],
        }

        fig = px.bar(
            x=metrics_data["Configuration"],
            y=metrics_data["NDCG@10"],
            color=metrics_data["Configuration"],
            color_discrete_sequence=["#EF4444", "#10B981", "#3B82F6"],
        )
        fig.update_layout(
            showlegend=False,
            yaxis_title="NDCG@10",
            yaxis_range=[0, 1],
            margin=dict(l=20, r=20, t=30, b=20),
        )
        st.plotly_chart(fig, use_container_width=True)

        # Per-query breakdown
        if comparison.per_query_comparison:
            st.markdown("#### Per-Query Breakdown")

            df = pd.DataFrame(comparison.per_query_comparison)
            df["improvement"] = (
                (df["rerank_ndcg"] - df["original_ndcg"]) / df["original_ndcg"] * 100
            ).round(1)
            df["improvement"] = df["improvement"].apply(lambda x: f"+{x:.1f}%" if x > 0 else f"{x:.1f}%")

            st.dataframe(
                df[["query", "original_ndcg", "cleaned_ndcg", "rerank_ndcg", "improvement"]].rename(
                    columns={
                        "query": "Query",
                        "original_ndcg": "Original",
                        "cleaned_ndcg": "Cleaned",
                        "rerank_ndcg": "With Rerank",
                        "improvement": "Improvement",
                    }
                ),
                use_container_width=True,
            )

        # Hard-Distractor & Failure Analysis
        if st.session_state.get("distractor_report") is not None:
            st.divider()
            st.markdown("#### Hard-Distractor & Failure Analysis")
            dist_report = st.session_state.distractor_report
            fb = st.session_state.get("failure_breakdown") or {}
            orig_fb = fb.get("original", {})
            clean_fb = fb.get("cleaned", {})

            dcol1, dcol2, dcol3 = st.columns(3)
            with dcol1:
                st.metric("Queries with Displacement", dist_report.queries_with_displacement)
            with dcol2:
                st.metric("Distractor Documents", len(dist_report.distractors))
            with dcol3:
                st.metric("Cleaned FP1 (Lost Answers)", clean_fb.get("fp1_missing_content", 0))

            st.caption(
                f"Failure breakdown — Original: OK {orig_fb.get('ok', 0)} / FP2 {orig_fb.get('fp2_missed_top_ranked', 0)} "
                f"· Cleaned: OK {clean_fb.get('ok', 0)} / FP1 {clean_fb.get('fp1_missing_content', 0)} / "
                f"FP2 {clean_fb.get('fp2_missed_top_ranked', 0)}"
            )
            if dist_report.top_distractors:
                st.dataframe(
                    pd.DataFrame(dist_report.top_distractors[:10])[["doc_id", "displacements", "queries"]],
                    use_container_width=True,
                )

        # Navigation
        st.divider()
        col1, col2 = st.columns(2)
        with col1:
            if st.button("← Back to Scan", use_container_width=True):
                st.session_state.current_page = "scan"
                st.rerun()
        with col2:
            if st.button("Generate Report →", type="primary", use_container_width=True):
                st.session_state.current_page = "report"
                st.rerun()


def render_report_page():
    """Render report generation page."""
    st.markdown('<p class="main-header">📄 Ticket Resolution Report</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">Generate a professional report for ticket documentation</p>',
        unsafe_allow_html=True
    )

    if not st.session_state.scan_result:
        st.warning("Please complete the quality scan first")
        return

    # Report options
    col1, col2 = st.columns(2)

    with col1:
        customer_name = st.text_input("Customer Name", placeholder="ACME Corp")
        ticket_id = st.text_input("Ticket ID", placeholder="P1-2025-0001")

    with col2:
        st.markdown("#### Include in Report")
        include_duplicates = st.checkbox("Duplicate List", value=True)
        include_query_breakdown = st.checkbox("Query Breakdown", value=True)
        include_recommendations = st.checkbox("Recommendations", value=True)

    st.divider()

    # Report preview
    st.markdown("### Report Preview")

    scan_result = st.session_state.scan_result
    cleaned_result = st.session_state.cleaned_result
    comparison = st.session_state.comparison_result

    # Build report content
    report_content = f"""
# TICKET RESOLUTION REPORT

**Generated:** {pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")}
**Customer:** {customer_name or "N/A"}
**Ticket ID:** {ticket_id or "N/A"}

---

## EXECUTIVE SUMMARY

| Metric | Before | After | Improvement |
|--------|--------|-------|-------------|
| Data Quality Score | {scan_result.overall_quality_score:.0%} | - | - |
| Total Documents | {scan_result.total_documents} | {cleaned_result.cleaned_count if cleaned_result else "N/A"} | {f"-{cleaned_result.removed_count}" if cleaned_result else "N/A"} |
"""

    if comparison:
        report_content += f"""| NDCG@10 | {comparison.original_metrics.ndcg_at_k:.2%} | {comparison.cleaned_with_rerank_metrics.ndcg_at_k:.2%} | +{comparison.improvement.get("ndcg_rerank_improvement", 0):.1f}% |
| Hit Rate@10 | {comparison.original_metrics.hit_rate_at_k:.2%} | {comparison.cleaned_with_rerank_metrics.hit_rate_at_k:.2%} | - |
"""

    report_content += """
---

## ROOT CAUSE ANALYSIS

### Data Quality Issues Detected:
"""

    for issue_type, count in scan_result.issues_breakdown.items():
        report_content += f"- **{issue_type}**: {count} documents\n"

    if include_recommendations:
        report_content += """
---

## RECOMMENDATIONS

1. **Implement deduplication** in data ingestion pipeline to prevent future duplicates
2. **Add minimum length validation** (10+ characters) to filter meaningless content
3. **Use Cohere Rerank 3.5** in production retrieval for optimal accuracy
4. **Schedule monthly data quality audits** using this scanner tool
"""

    report_content += """
---

*Report generated by Embed Data Quality Scanner*
*Powered by Cohere Embed v3 & Rerank 3.5*
"""

    st.markdown(report_content)

    st.divider()

    # Download buttons
    col1, col2 = st.columns(2)

    with col1:
        st.download_button(
            label="📥 Download Report (Markdown)",
            data=report_content,
            file_name=f"ticket_resolution_report_{ticket_id or 'report'}.md",
            mime="text/markdown",
            use_container_width=True,
        )

    with col2:
        # CSV export of scan results
        if cleaned_result:
            removed_df = pd.DataFrame([
                {"id": d["id"], "reason": "quality_issue", "text": d["text"][:100]}
                for d in cleaned_result.removed_documents
            ])
            csv_buffer = io.StringIO()
            removed_df.to_csv(csv_buffer, index=False)

            st.download_button(
                label="📥 Download Removed Documents (CSV)",
                data=csv_buffer.getvalue(),
                file_name=f"removed_documents_{ticket_id or 'export'}.csv",
                mime="text/csv",
                use_container_width=True,
            )

    # Navigation
    st.divider()
    col1, col2 = st.columns(2)
    with col1:
        if st.button("← Back to Benchmark", use_container_width=True):
            st.session_state.current_page = "benchmark"
            st.rerun()
    with col2:
        if st.button("Start New Session", type="primary", use_container_width=True):
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            st.rerun()


def main():
    """Main application entry point."""
    init_session_state()
    render_sidebar()

    # Route to current page
    page = st.session_state.get("current_page", "upload")

    if page == "upload":
        render_upload_page()
    elif page == "scan":
        render_scan_page()
    elif page == "benchmark":
        render_benchmark_page()
    elif page == "report":
        render_report_page()


if __name__ == "__main__":
    main()
