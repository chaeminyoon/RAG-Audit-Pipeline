"""Unit tests for TextChunker edge cases."""

from src.ingest import ChunkStrategy, TextChunker
from src.ingest.chunker import Document


def test_fixed_size_terminates_when_overlap_exceeds_min_chunk():
    chunker = TextChunker(chunk_size=100, chunk_overlap=64, min_chunk_size=1)
    long_text = " ".join(["word"] * 120)
    chunks = chunker.chunk([Document(id="doc1", text=long_text)], strategy=ChunkStrategy.FIXED_SIZE)
    assert len(chunks) >= 2
    assert all(c.metadata["parent_id"] == "doc1" for c in chunks)


def test_sentence_chunking_preserves_parent_metadata():
    chunker = TextChunker(chunk_size=120, chunk_overlap=32, min_chunk_size=10)
    text = (
        "First sentence gives background on biomedical evidence. "
        "Second sentence describes controlled experimental outcomes. "
        "Third sentence summarizes statistical confidence intervals."
    )
    chunks = chunker.chunk([Document(id="s1", text=text)], strategy=ChunkStrategy.SENTENCE)
    assert len(chunks) >= 2
    assert all(c.metadata["parent_id"] == "s1" for c in chunks)
