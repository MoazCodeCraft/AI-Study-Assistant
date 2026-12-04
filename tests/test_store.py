"""Tests for SQLite + NumPy hybrid vector store."""

from __future__ import annotations

from pathlib import Path

from app.ingest import ParsedChunk
from app.store import StudyVectorStore


def test_store_crud_and_hybrid_search(tmp_path: Path):
    store = StudyVectorStore(tmp_path / "test.db")
    chunks = [
        ParsedChunk(0, 1, "Intro", "Photosynthesis converts light energy into chemical energy in chloroplasts."),
        ParsedChunk(1, 2, "Math", "Eigenvalues satisfy det(A - lambda I) = 0 in linear algebra."),
        ParsedChunk(2, 3, "Physics", "Newton's second law states that F = ma."),
    ]
    embeddings = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ]

    doc = store.add_document(
        filename="science.txt",
        file_type="text",
        content_hash="abc123",
        num_pages=3,
        chunks=chunks,
        embeddings=embeddings,
    )
    assert doc.num_chunks == 3
    assert store.find_by_hash("abc123") is not None
    assert store.stats() == (1, 3)

    hits = store.hybrid_search(
        query_text="linear algebra eigenvalues",
        query_embedding=[0.0, 0.95, 0.05, 0.0],
        top_k=2,
    )
    assert len(hits) == 2
    assert hits[0].page == 2
    assert "Eigenvalues" in hits[0].text

    sampled = store.sample_representative_chunks(limit=2)
    assert len(sampled) == 2

    assert store.delete_document(doc.id) is True
    assert store.stats() == (0, 0)
