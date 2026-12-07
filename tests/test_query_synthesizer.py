"""Tests for unlabeled-corpus QuerySynthesizer."""

import json
import urllib.error
from unittest.mock import MagicMock, patch

import pytest

from src.evalgen import QuerySynthesizer


SAMPLE_DOCS = [
    {
        "id": "d1",
        "text": (
            "CloudPort enforces an API rate limit of 300 requests per minute. "
            "Exceeding this quota immediately returns HTTP 429 responses."
        ),
    },
    {
        "id": "d2",
        "text": (
            "DataBridge stores automated snapshots every 6 hours across two regions. "
            "Retention lasts for 30 days by default."
        ),
    },
    {
        "id": "d3",
        "text": (
            "SecureGate login sessions expire after 60 minutes of inactivity. "
            "Users must re-authenticate when tokens expire."
        ),
    },
    {
        "id": "d4",
        "text": (
            "클라우드포트의 기본 저장 용량은 50GB이며 관리 콘솔에서 확장할 수 있습니다. "
            "휴지통 보관 기간은 30일입니다."
        ),
    },
]


class TestHeuristicSynthesis:
    def test_deterministic_with_same_seed(self):
        a = QuerySynthesizer(mode="heuristic", seed=42).synthesize(SAMPLE_DOCS, n_queries=4)
        b = QuerySynthesizer(mode="heuristic", seed=42).synthesize(SAMPLE_DOCS, n_queries=4)
        assert a == b
        assert len(a) == 4
        for q in a:
            assert q["query_id"].startswith("synth_")
            assert isinstance(q["query"], str) and q["query"].endswith("?")
            assert len(q["relevant_doc_ids"]) >= 1

    def test_different_seed_changes_output_order(self):
        a = QuerySynthesizer(mode="heuristic", seed=1).synthesize(SAMPLE_DOCS, n_queries=4)
        b = QuerySynthesizer(mode="heuristic", seed=99).synthesize(SAMPLE_DOCS, n_queries=4)
        assert [q["query"] for q in a] != [q["query"] for q in b]

    def test_handles_empty_and_short_documents(self):
        assert QuerySynthesizer().synthesize([], n_queries=5) == []
        short_only = [
            {"id": "s1", "text": ""},
            {"id": "s2", "text": "   "},
            {"id": "s3", "text": "ㅎㅎ"},
            {"id": "s4", "text": "ok"},
        ]
        assert QuerySynthesizer().synthesize(short_only, n_queries=5) == []

        mixed = short_only + SAMPLE_DOCS[:2]
        out = QuerySynthesizer(seed=42).synthesize(mixed, n_queries=5)
        all_rel = {rid for q in out for rid in q["relevant_doc_ids"]}
        assert all_rel.issubset({"d1", "d2"})
        assert len(out) >= 2

    def test_deduplicated_query_output_and_duplicate_doc_pairing(self):
        docs_with_dups = SAMPLE_DOCS + [
            {"id": "d1_copy", "text": SAMPLE_DOCS[0]["text"]},
            {"id": "d2_copy", "text": "  " + SAMPLE_DOCS[1]["text"] + "  "},
        ]
        out = QuerySynthesizer(seed=7).synthesize(docs_with_dups, n_queries=10)
        normalized_queries = [" ".join(q["query"].split()).lower() for q in out]
        assert len(normalized_queries) == len(set(normalized_queries))

        d1_queries = [q for q in out if "d1" in q["relevant_doc_ids"]]
        assert d1_queries
        assert set(d1_queries[0]["relevant_doc_ids"]) == {"d1", "d1_copy"}

    def test_invalid_mode_raises(self):
        with pytest.raises(ValueError):
            QuerySynthesizer(mode="unknown")


class TestLLMSynthesisAndFallback:
    def test_llm_missing_key_falls_back_to_heuristic(self, monkeypatch):
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        synth = QuerySynthesizer(mode="llm", seed=42, fallback_to_heuristic=True)
        out = synth.synthesize(SAMPLE_DOCS, n_queries=3)
        expected = QuerySynthesizer(mode="heuristic", seed=42).synthesize(SAMPLE_DOCS, n_queries=3)
        assert out == expected

    def test_llm_missing_key_raises_when_fallback_disabled(self, monkeypatch):
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        synth = QuerySynthesizer(mode="llm", fallback_to_heuristic=False)
        with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
            synth.synthesize(SAMPLE_DOCS, n_queries=2)

    def test_llm_network_error_falls_back_cleanly(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")
        with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("offline")):
            synth = QuerySynthesizer(mode="llm", seed=42, fallback_to_heuristic=True)
            out = synth.synthesize(SAMPLE_DOCS, n_queries=2)
        expected = QuerySynthesizer(mode="heuristic", seed=42).synthesize(SAMPLE_DOCS, n_queries=2)
        assert out == expected

    def test_llm_success_and_round_trip_filter(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")

        def fake_urlopen(req, timeout=20):
            payload = json.loads(req.data.decode("utf-8"))
            user_text = payload["messages"][1]["content"]
            if "CloudPort" in user_text:
                answer = "What is CloudPort's API rate limit and HTTP error code?"
            elif "DataBridge" in user_text:
                answer = "How often does DataBridge store snapshots and for how many days?"
            elif "SecureGate" in user_text:
                answer = "When do SecureGate login sessions expire?"
            else:
                # Deliberately off-topic query to verify round-trip filter drops it
                answer = "Completely unrelated astrophysics question about black holes?"
            resp = MagicMock()
            resp.read.return_value = json.dumps({
                "choices": [{"message": {"content": answer}}]
            }).encode("utf-8")
            resp.__enter__ = lambda s: s
            resp.__exit__ = lambda s, *args: None
            return resp

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            synth = QuerySynthesizer(
                mode="llm",
                seed=42,
                round_trip_filter=True,
                round_trip_top_k=2,
            )
            out = synth.synthesize(SAMPLE_DOCS, n_queries=4)

        queries_text = [q["query"] for q in out]
        assert "Completely unrelated astrophysics question about black holes?" not in queries_text
        assert len(out) >= 2
