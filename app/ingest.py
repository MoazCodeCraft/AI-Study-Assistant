"""Document extraction and section-aware text chunking for study materials."""

from __future__ import annotations

import hashlib
import io
import re
from dataclasses import dataclass
from pathlib import Path

from docx import Document as DocxDocument
from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".markdown"}


@dataclass(frozen=True)
class PageSegment:
    """Extracted text segment tied to a 1-based page/section number."""

    page: int
    section: str
    text: str


@dataclass(frozen=True)
class ParsedChunk:
    """A chunk ready for embedding and storage."""

    chunk_index: int
    page: int
    section: str
    text: str


def compute_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _detect_heading(block: str, fallback: str = "") -> str:
    first_line = block.splitlines()[0].strip() if block.strip() else ""
    if first_line.startswith("#"):
        return first_line.lstrip("#").strip()[:120]
    if 3 <= len(first_line) <= 80 and (
        first_line.istitle() or first_line.isupper() or re.match(r"^(Chapter|Section|Unit|Module|Lecture)\s+\d+", first_line, re.I)
    ):
        return first_line[:120]
    return fallback


def extract_segments(filename: str, data: bytes) -> tuple[str, list[PageSegment]]:
    """Extract normalized PageSegments from PDF, DOCX, TXT, or Markdown bytes."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}'. Supported types: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    if ext == ".pdf":
        reader = PdfReader(io.BytesIO(data))
        segments: list[PageSegment] = []
        last_section = ""
        for idx, page in enumerate(reader.pages, start=1):
            raw = page.extract_text() or ""
            cleaned = _clean_text(raw)
            if not cleaned:
                continue
            section = _detect_heading(cleaned, fallback=last_section)
            if section:
                last_section = section
            segments.append(PageSegment(page=idx, section=section, text=cleaned))
        if not segments:
            raise ValueError("No readable text could be extracted from this PDF (it may be scanned/image-only).")
        return "pdf", segments

    if ext == ".docx":
        doc = DocxDocument(io.BytesIO(data))
        blocks: list[tuple[str, str]] = []
        current_section = ""
        current_lines: list[str] = []

        for para in doc.paragraphs:
            txt = para.text.strip()
            if not txt:
                continue
            style_name = (para.style.name or "").lower() if para.style else ""
            if "heading" in style_name or "title" in style_name:
                if current_lines:
                    blocks.append((current_section, "\n\n".join(current_lines)))
                    current_lines = []
                current_section = txt[:120]
                current_lines.append(txt)
            else:
                current_lines.append(txt)

        if current_lines:
            blocks.append((current_section, "\n\n".join(current_lines)))

        # Also extract table text if present
        table_lines: list[str] = []
        for table in doc.tables:
            for row in table.rows:
                cells = [c.text.strip() for c in row.cells if c.text.strip()]
                if cells:
                    table_lines.append(" | ".join(cells))
        if table_lines:
            blocks.append(("Tables", "\n".join(table_lines)))

        cleaned_blocks = [(sec, _clean_text(txt)) for sec, txt in blocks if _clean_text(txt)]
        segments = [
            PageSegment(page=i, section=sec, text=txt)
            for i, (sec, txt) in enumerate(cleaned_blocks, start=1)
        ]
        if not segments:
            raise ValueError("No readable text found in DOCX file.")
        return "docx", segments

    # TXT / Markdown
    try:
        decoded = data.decode("utf-8")
    except UnicodeDecodeError:
        decoded = data.decode("latin-1")

    cleaned = _clean_text(decoded)
    if not cleaned:
        raise ValueError("Uploaded text file is empty.")

    # Split Markdown by top/second level headings into logical sections; plain text by ~3500-char pages
    if ext in {".md", ".markdown"}:
        parts = [p.strip() for p in re.split(r"(?m)(?=^#{1,2}\s+)", cleaned) if p.strip()]
        segments = [
            PageSegment(page=idx, section=_detect_heading(part), text=part)
            for idx, part in enumerate(parts, start=1)
        ]
        return "markdown", segments

    # Plain text: split into virtual pages of ~3500 chars on paragraph boundaries
    paragraphs = [p.strip() for p in cleaned.split("\n\n") if p.strip()]
    segments = []
    buf: list[str] = []
    buf_len = 0
    page_num = 1
    current_section = ""
    for para in paragraphs:
        if buf and buf_len + len(para) > 3500:
            joined = "\n\n".join(buf)
            current_section = _detect_heading(joined, fallback=current_section)
            segments.append(PageSegment(page=page_num, section=current_section, text=joined))
            page_num += 1
            buf = [para]
            buf_len = len(para)
        else:
            buf.append(para)
            buf_len += len(para) + 2
    if buf:
        joined = "\n\n".join(buf)
        current_section = _detect_heading(joined, fallback=current_section)
        segments.append(PageSegment(page=page_num, section=current_section, text=joined))

    return "text", segments


def _split_long_block(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split a block exceeding chunk_size along sentence or word boundaries."""
    if len(text) <= chunk_size:
        return [text]

    # Prefer sentence boundaries first
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks: list[str] = []
    current = ""

    for sent in sentences:
        if len(sent) > chunk_size:
            # Flush current buffer, then hard-slice oversized sentence by words
            if current:
                chunks.append(current.strip())
                current = ""
            words = sent.split()
            word_buf = ""
            for word in words:
                candidate = f"{word_buf} {word}".strip() if word_buf else word
                if len(candidate) <= chunk_size:
                    word_buf = candidate
                else:
                    if word_buf:
                        chunks.append(word_buf)
                    if len(word) > chunk_size:
                        for start in range(0, len(word), chunk_size):
                            chunks.append(word[start : start + chunk_size])
                        word_buf = ""
                    else:
                        word_buf = word
            if word_buf:
                current = word_buf
            continue

        candidate = f"{current} {sent}".strip() if current else sent
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            chunks.append(current.strip())
            tail = current[-overlap:].strip() if overlap > 0 else ""
            if tail and len(tail) + len(sent) + 1 <= chunk_size:
                # Start overlap on a clean word boundary
                space_idx = tail.find(" ")
                if space_idx != -1 and space_idx + 1 < len(tail):
                    tail = tail[space_idx + 1 :]
                current = f"{tail} {sent}".strip()
            else:
                current = sent

    if current.strip():
        chunks.append(current.strip())
    return chunks


def chunk_segments(
    segments: list[PageSegment],
    chunk_size: int = 1400,
    overlap: int = 220,
) -> list[ParsedChunk]:
    """Chunk extracted page segments while preserving paragraph boundaries and metadata."""
    chunks: list[ParsedChunk] = []
    chunk_idx = 0

    for seg in segments:
        paragraphs = [p.strip() for p in seg.text.split("\n\n") if p.strip()]
        buf: list[str] = []
        buf_len = 0

        def flush_buffer() -> None:
            nonlocal chunk_idx, buf, buf_len
            if not buf:
                return
            combined = "\n\n".join(buf).strip()
            for piece in _split_long_block(combined, chunk_size, overlap):
                chunks.append(
                    ParsedChunk(
                        chunk_index=chunk_idx,
                        page=seg.page,
                        section=seg.section,
                        text=piece,
                    )
                )
                chunk_idx += 1
            buf = []
            buf_len = 0

        for para in paragraphs:
            if len(para) > chunk_size:
                flush_buffer()
                for piece in _split_long_block(para, chunk_size, overlap):
                    chunks.append(
                        ParsedChunk(
                            chunk_index=chunk_idx,
                            page=seg.page,
                            section=seg.section,
                            text=piece,
                        )
                    )
                    chunk_idx += 1
                continue

            if buf and buf_len + len(para) + 2 > chunk_size:
                prev_text = "\n\n".join(buf)
                flush_buffer()
                if overlap > 0 and len(prev_text) > 40:
                    tail = prev_text[-overlap:].strip()
                    space_idx = tail.find(" ")
                    if space_idx != -1 and space_idx + 1 < len(tail):
                        tail = tail[space_idx + 1 :]
                    if tail and len(tail) + len(para) + 2 <= chunk_size:
                        buf = [tail, para]
                        buf_len = len(tail) + len(para) + 2
                        continue
            buf.append(para)
            buf_len += len(para) + 2

        flush_buffer()

    return chunks
