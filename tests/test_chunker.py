"""Tests for RAG pipeline components."""

import pytest
from src.chunker import chunk_document


class TestChunker:
    def test_basic_chunking(self):
        text = "This is sentence one. This is sentence two. This is sentence three."
        chunks = chunk_document(text, chunk_size=50, overlap=10)
        assert len(chunks) > 0
        assert all(isinstance(c, str) for c in chunks)

    def test_empty_text(self):
        assert chunk_document("") == []
        assert chunk_document("   ") == []

    def test_single_sentence(self):
        text = "This is a single sentence."
        chunks = chunk_document(text, chunk_size=1000)
        assert len(chunks) == 1

    def test_overlap(self):
        text = "A. B. C. D. E. F. G. H. I. J."
        chunks = chunk_document(text, chunk_size=10, overlap=5)
        assert len(chunks) > 1
