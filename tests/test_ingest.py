"""Tests for document extraction and chunking."""

from __future__ import annotations

import io
import pytest
from docx import Document as DocxDocument

from app.ingest import chunk_segments, extract_segments


def test_markdown_extraction_and_chunking():
    md = (
        "# Chapter 1: Neural Networks\n\n"
        "A perceptron computes a weighted sum of inputs and applies an activation function.\n\n"
        "# Chapter 2: Backpropagation\n\n"
        + ("Gradient descent updates weights iteratively using partial derivatives. " * 35)
    ).encode("utf-8")

    file_type, segments = extract_segments("lecture_notes.md", md)
    assert file_type == "markdown"
    assert len(segments) == 2
    assert segments[0].section == "Chapter 1: Neural Networks"
    assert segments[1].section == "Chapter 2: Backpropagation"

    chunks = chunk_segments(segments, chunk_size=350, overlap=60)
    assert len(chunks) > 2
    assert all(len(c.text) <= 350 for c in chunks)
    assert chunks[0].page == 1


def test_docx_extraction():
    doc = DocxDocument()
    doc.add_heading("Mitochondria", level=1)
    doc.add_paragraph("Mitochondria generate ATP through oxidative phosphorylation.")
    buf = io.BytesIO()
    doc.save(buf)

    file_type, segments = extract_segments("biology.docx", buf.getvalue())
    assert file_type == "docx"
    assert len(segments) >= 1
    assert "ATP" in segments[0].text
    assert segments[0].section == "Mitochondria"


def test_unsupported_and_empty_inputs():
    with pytest.raises(ValueError, match="Unsupported file type"):
        extract_segments("slides.pptx", b"data")

    with pytest.raises(ValueError, match="empty"):
        extract_segments("notes.txt", b"   \n  ")
