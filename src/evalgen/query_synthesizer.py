"""
Unlabeled-corpus query synthesizer for RAG audit without ground_truth.csv.

Supports two modes:
- "heuristic" (default): fully offline, deterministic given `seed`, zero API keys.
  Uses TF-IDF term salience and sentence scoring to build factual lookup
  queries paired with their source document(s).
- "llm": optional OpenAI-compatible chat-completions API when OPENAI_API_KEY is
  set, with optional retrieval round-trip filtering and clean fallback/error
  handling when unavailable.
"""

from __future__ import annotations

import json
import os
import random
import re
import urllib.error
import urllib.request
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config import get_logger

logger = get_logger("evalgen.query_synthesizer")

_TOKEN_RE = re.compile(r"(?u)\b\w{2,}\b")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_HANGUL_RE = re.compile(r"[\uac00-\ud7a3]")
_ALPHA_RE = re.compile(r"[A-Za-z\uac00-\ud7a3]")

_STOPWORDS = frozenset({
    # English
    "the", "and", "for", "that", "with", "this", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "they", "their", "which", "when", "where",
    "what", "who", "how", "can", "could", "will", "would", "should", "may",
    "might", "into", "about", "than", "then", "also", "more", "most", "other",
    "such", "only", "been", "being", "between", "through", "during", "after",
    "before", "above", "below", "under", "over", "each", "both", "all", "any",
    "some", "there", "these", "those", "its", "our", "your",
    # Korean common functional suffixes/particles
    "있는", "있습니다", "합니다", "하는", "되는", "입니다", "대한", "관련",
    "통해", "위해", "경우", "따라", "에서", "으로", "까지", "부터", "하며",
    "하고", "또는", "그리고", "하지만", "등이", "등을", "것입니다", "수행합니다",
})

_EN_TEMPLATES = (
    "What does the document state about {phrase}?",
    "Which details are provided regarding {phrase}?",
    "How is {phrase} described in the corpus?",
    "What specific finding or rule applies to {phrase}?",
)

_KO_TEMPLATES = (
    "{phrase}에 대해 문서에서 설명하는 내용은 무엇인가요?",
    "{phrase}와 관련하여 확인되는 핵심 기준은 무엇인가요?",
    "{phrase}에 관한 주요 정보는 무엇인가요?",
    "{phrase}은 어떻게 정의되거나 적용되나요?",
)


def _normalize_text(text: str) -> str:
    return " ".join(text.split()).lower()


def _is_korean(text: str) -> bool:
    alphas = _ALPHA_RE.findall(text)
    if not alphas:
        return False
    hangul = _HANGUL_RE.findall(text)
    return (len(hangul) / len(alphas)) > 0.2


def _split_sentences(text: str) -> List[str]:
    parts = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text.strip()) if s.strip()]
    return parts if parts else ([text.strip()] if text.strip() else [])


class QuerySynthesizer:
    """
    Synthesize factual lookup evaluation queries from an unlabeled corpus.

    Output records match the repository's ground_truth schema:
        {"query_id": str, "query": str, "relevant_doc_ids": List[str]}
    """

    def __init__(
        self,
        mode: str = "heuristic",
        seed: int = 42,
        min_doc_chars: int = 20,
        min_doc_tokens: int = 3,
        openai_api_key: Optional[str] = None,
        openai_base_url: Optional[str] = None,
        llm_model: str = "gpt-4o-mini",
        fallback_to_heuristic: bool = True,
        round_trip_filter: bool = False,
        round_trip_top_k: int = 10,
        embedding_provider=None,
    ):
        if mode not in ("heuristic", "llm"):
            raise ValueError(f"Unknown mode '{mode}': expected 'heuristic' or 'llm'")
        self.mode = mode
        self.seed = seed
        self.min_doc_chars = min_doc_chars
        self.min_doc_tokens = min_doc_tokens
        self.openai_api_key = openai_api_key
        self.openai_base_url = openai_base_url or os.environ.get(
            "OPENAI_BASE_URL", "https://api.openai.com/v1"
        )
        self.llm_model = llm_model
        self.fallback_to_heuristic = fallback_to_heuristic
        self.round_trip_filter = round_trip_filter
        self.round_trip_top_k = round_trip_top_k
        self.embedding_provider = embedding_provider

    def synthesize(
        self,
        documents: List[Dict],
        n_queries: int = 20,
        text_key: str = "text",
        id_key: str = "id",
    ) -> List[Dict]:
        """
        Synthesize up to `n_queries` deduplicated factual queries.

        Args:
            documents: List of document dicts containing id and text.
            n_queries: Target number of queries to generate.
            text_key: Key for document text.
            id_key: Key for document ID.

        Returns:
            List of query dicts: {"query_id", "query", "relevant_doc_ids"}.
        """
        if n_queries <= 0 or not documents:
            return []

        valid_docs, norm_to_ids = self._prepare_valid_documents(
            documents, text_key=text_key, id_key=id_key
        )
        if not valid_docs:
            logger.warning("No valid documents met minimum length for query synthesis")
            return []

        if self.mode == "llm":
            queries = self._synthesize_llm(
                valid_docs=valid_docs,
                norm_to_ids=norm_to_ids,
                n_queries=n_queries,
                text_key=text_key,
                id_key=id_key,
            )
        else:
            queries = self._synthesize_heuristic(
                valid_docs=valid_docs,
                norm_to_ids=norm_to_ids,
                n_queries=n_queries,
                text_key=text_key,
                id_key=id_key,
            )

        if self.round_trip_filter and queries:
            queries = self._apply_round_trip_filter(
                queries=queries,
                valid_docs=valid_docs,
                text_key=text_key,
                id_key=id_key,
            )

        # Re-number cleanly after any filtering
        for i, q in enumerate(queries):
            q["query_id"] = f"synth_{i:03d}"

        return queries[:n_queries]

    def _prepare_valid_documents(
        self,
        documents: List[Dict],
        text_key: str,
        id_key: str,
    ) -> Tuple[List[Dict], Dict[str, List[str]]]:
        """Filter empty/short documents and group exact-duplicate IDs."""
        valid_docs: List[Dict] = []
        norm_to_ids: Dict[str, List[str]] = {}

        for idx, doc in enumerate(documents):
            text = (doc.get(text_key) or "").strip()
            if len(text) < self.min_doc_chars:
                continue
            tokens = _TOKEN_RE.findall(text)
            if len(tokens) < self.min_doc_tokens:
                continue
            doc_id = str(doc.get(id_key, idx))
            norm = _normalize_text(text)
            norm_to_ids.setdefault(norm, []).append(doc_id)
            valid_docs.append({**doc, id_key: doc_id, text_key: text})

        return valid_docs, norm_to_ids

    def _build_tfidf_matrix(
        self, texts: List[str]
    ) -> Tuple[TfidfVectorizer, np.ndarray, np.ndarray]:
        vectorizer = TfidfVectorizer(
            token_pattern=r"(?u)\b\w{2,}\b",
            lowercase=True,
            min_df=1,
        )
        matrix = vectorizer.fit_transform(texts)
        feature_names = vectorizer.get_feature_names_out()
        return vectorizer, matrix, feature_names

    def _score_sentences(
        self,
        text: str,
        term_weights: Dict[str, float],
    ) -> List[Tuple[float, str]]:
        """Score sentences by TF-IDF salience, returning descending (score, sent)."""
        sentences = _split_sentences(text)
        scored: List[Tuple[float, str]] = []
        for sent in sentences:
            tokens = _TOKEN_RE.findall(sent)
            if len(tokens) < 3:
                continue
            content_tokens = [t for t in tokens if t.lower() not in _STOPWORDS]
            if not content_tokens:
                content_tokens = tokens
            salience = sum(term_weights.get(t.lower(), 0.0) for t in content_tokens)
            # Mild preference for sentences with numeric/entity signals
            has_digit = 1.15 if any(ch.isdigit() for ch in sent) else 1.0
            norm_score = (salience / (len(content_tokens) ** 0.5)) * has_digit
            scored.append((norm_score, sent))

        if not scored and text.strip():
            scored.append((1.0, text.strip()[:240]))
        scored.sort(key=lambda x: -x[0])
        return scored

    def _extract_salient_phrase(
        self,
        sentence: str,
        term_weights: Dict[str, float],
        max_terms: int = 4,
    ) -> str:
        """Select top salient terms from `sentence` in original word order."""
        tokens = _TOKEN_RE.findall(sentence)
        seen_lower: Set[str] = set()
        candidates: List[Tuple[int, float, str]] = []

        for pos, tok in enumerate(tokens):
            low = tok.lower()
            if low in _STOPWORDS or low in seen_lower:
                continue
            seen_lower.add(low)
            weight = term_weights.get(low, 0.0)
            candidates.append((pos, weight, tok))

        if not candidates:
            fallback_tokens = [t for t in tokens[:6]]
            return " ".join(fallback_tokens)

        top = sorted(candidates, key=lambda x: (-x[1], x[0]))[:max_terms]
        top_in_order = sorted(top, key=lambda x: x[0])
        return " ".join(t[2] for t in top_in_order)

    def _synthesize_heuristic(
        self,
        valid_docs: List[Dict],
        norm_to_ids: Dict[str, List[str]],
        n_queries: int,
        text_key: str,
        id_key: str,
    ) -> List[Dict]:
        """Deterministic offline TF-IDF + sentence-salience query synthesis."""
        rng = random.Random(self.seed)

        # Deduplicate representative docs by normalized text while keeping all matching IDs
        unique_docs: List[Dict] = []
        seen_norms: Set[str] = set()
        for doc in valid_docs:
            norm = _normalize_text(doc[text_key])
            if norm not in seen_norms:
                seen_norms.add(norm)
                unique_docs.append(doc)

        texts = [d[text_key] for d in unique_docs]
        _, tfidf_matrix, feature_names = self._build_tfidf_matrix(texts)

        # Deterministic doc ordering
        indices = list(range(len(unique_docs)))
        rng.shuffle(indices)

        # Precompute ranked sentences and term weights per unique doc
        doc_candidates: List[Tuple[Dict, Dict[str, float], List[Tuple[float, str]]]] = []
        for idx in indices:
            doc = unique_docs[idx]
            row = tfidf_matrix.getrow(idx)
            term_weights = {
                feature_names[col]: float(val)
                for col, val in zip(row.indices, row.data)
            }
            ranked_sents = self._score_sentences(doc[text_key], term_weights)
            doc_candidates.append((doc, term_weights, ranked_sents))

        queries: List[Dict] = []
        seen_queries: Set[str] = set()
        max_rounds = max((len(c[2]) for c in doc_candidates), default=1)

        for round_idx in range(max_rounds):
            for doc, term_weights, ranked_sents in doc_candidates:
                if len(queries) >= n_queries:
                    break
                if round_idx >= len(ranked_sents):
                    continue

                _, sentence = ranked_sents[round_idx]
                phrase = self._extract_salient_phrase(sentence, term_weights)
                if not phrase:
                    continue

                templates = _KO_TEMPLATES if _is_korean(sentence) else _EN_TEMPLATES
                start_tpl = rng.randrange(len(templates))
                rel_ids = list(norm_to_ids[_normalize_text(doc[text_key])])

                for offset in range(len(templates)):
                    template = templates[(start_tpl + offset) % len(templates)]
                    query_text = template.format(phrase=phrase).strip()
                    norm_q = _normalize_text(query_text)
                    if norm_q not in seen_queries:
                        seen_queries.add(norm_q)
                        queries.append({
                            "query_id": f"synth_{len(queries):03d}",
                            "query": query_text,
                            "relevant_doc_ids": rel_ids,
                        })
                        break

            if len(queries) >= n_queries:
                break

        return queries

    def _call_llm_for_doc(self, doc_text: str, api_key: str) -> str:
        """Call an OpenAI-compatible chat-completions endpoint for one passage."""
        endpoint = self.openai_base_url.rstrip("/") + "/chat/completions"
        lang_hint = "Korean" if _is_korean(doc_text) else "English"
        payload = {
            "model": self.llm_model,
            "temperature": 0.2,
            "max_tokens": 96,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Generate a single concise, specific factual lookup question "
                        f"in {lang_hint} that can be answered directly by the passage. "
                        "Output only the question text."
                    ),
                },
                {"role": "user", "content": doc_text[:2000]},
            ],
        }
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return body["choices"][0]["message"]["content"].strip()

    def _synthesize_llm(
        self,
        valid_docs: List[Dict],
        norm_to_ids: Dict[str, List[str]],
        n_queries: int,
        text_key: str,
        id_key: str,
    ) -> List[Dict]:
        """Generate paraphrased factual questions via an OpenAI-compatible API."""
        api_key = self.openai_api_key or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            msg = "OPENAI_API_KEY not set for QuerySynthesizer(mode='llm')"
            if self.fallback_to_heuristic:
                logger.warning(f"{msg}; falling back to heuristic mode")
                return self._synthesize_heuristic(
                    valid_docs, norm_to_ids, n_queries, text_key, id_key
                )
            raise RuntimeError(msg)

        rng = random.Random(self.seed)
        unique_docs: List[Dict] = []
        seen_norms: Set[str] = set()
        for doc in valid_docs:
            norm = _normalize_text(doc[text_key])
            if norm not in seen_norms:
                seen_norms.add(norm)
                unique_docs.append(doc)
        rng.shuffle(unique_docs)

        queries: List[Dict] = []
        seen_queries: Set[str] = set()

        for doc in unique_docs:
            if len(queries) >= n_queries:
                break
            try:
                query_text = self._call_llm_for_doc(doc[text_key], api_key)
            except (urllib.error.URLError, TimeoutError, KeyError, ValueError, OSError) as exc:
                msg = f"LLM query synthesis failed: {exc}"
                if self.fallback_to_heuristic:
                    logger.warning(f"{msg}; falling back to heuristic mode")
                    return self._synthesize_heuristic(
                        valid_docs, norm_to_ids, n_queries, text_key, id_key
                    )
                raise RuntimeError(msg) from exc

            norm_q = _normalize_text(query_text)
            if query_text and norm_q not in seen_queries:
                seen_queries.add(norm_q)
                rel_ids = list(norm_to_ids[_normalize_text(doc[text_key])])
                queries.append({
                    "query_id": f"synth_{len(queries):03d}",
                    "query": query_text,
                    "relevant_doc_ids": rel_ids,
                })

        return queries

    def _apply_round_trip_filter(
        self,
        queries: List[Dict],
        valid_docs: List[Dict],
        text_key: str,
        id_key: str,
    ) -> List[Dict]:
        """Keep only queries whose source doc(s) appear in top-k retrieval."""
        doc_ids = [d[id_key] for d in valid_docs]
        doc_texts = [d[text_key] for d in valid_docs]
        query_texts = [q["query"] for q in queries]

        if self.embedding_provider is not None:
            doc_vecs = self.embedding_provider.embed_documents(doc_texts)
            q_vecs = np.vstack([
                self.embedding_provider.embed_query(qt) for qt in query_texts
            ])
            sims = cosine_similarity(q_vecs, doc_vecs)
        else:
            vec = TfidfVectorizer(token_pattern=r"(?u)\b\w{2,}\b", lowercase=True, min_df=1)
            doc_mat = vec.fit_transform(doc_texts)
            q_mat = vec.transform(query_texts)
            sims = cosine_similarity(q_mat, doc_mat)

        kept: List[Dict] = []
        top_k = min(self.round_trip_top_k, len(doc_ids))
        for idx, q in enumerate(queries):
            top_indices = np.argsort(-sims[idx])[:top_k]
            retrieved = {doc_ids[i] for i in top_indices}
            if retrieved & set(q["relevant_doc_ids"]):
                kept.append(q)

        logger.info(
            f"Round-trip filter kept {len(kept)}/{len(queries)} synthesized queries"
        )
        return kept
