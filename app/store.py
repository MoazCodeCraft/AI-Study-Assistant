"""SQLite + NumPy hybrid vector store with in-memory vectorized index cache."""

from __future__ import annotations

import math
import re
import sqlite3
import threading
import uuid
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from app.ingest import ParsedChunk
from app.schemas import DocumentOut

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]{2,}")
_STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
        "have", "has", "had", "not", "but", "what", "which", "who", "when", "where",
        "why", "how", "can", "could", "would", "should", "into", "about", "than",
        "then", "there", "their", "they", "them", "these", "those", "its", "your",
    }
)


def _tokenize(text: str) -> list[str]:
    return [tok for tok in _TOKEN_RE.findall(text.lower()) if tok not in _STOPWORDS]


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    filename: str
    chunk_index: int
    page: int
    section: str
    text: str
    score: float


@dataclass(frozen=True)
class _ChunkRecord:
    chunk_id: str
    doc_id: str
    filename: str
    chunk_index: int
    page: int
    section: str
    text: str
    embedding_dim: int
    vec: np.ndarray
    tf: Counter[str]
    token_len: int


@dataclass
class _CachedIndex:
    records: list[_ChunkRecord]
    matrices_by_dim: dict[int, tuple[np.ndarray, np.ndarray]]
    df: Counter[str]
    avg_dl: float


class StudyVectorStore:
    """Persistent SQLite-backed document & embedding store with cached hybrid search."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._index_cache: _CachedIndex | None = None
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    num_pages INTEGER NOT NULL,
                    num_chunks INTEGER NOT NULL,
                    char_count INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chunks (
                    id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    page INTEGER NOT NULL,
                    section TEXT NOT NULL DEFAULT '',
                    text TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    embedding_dim INTEGER NOT NULL,
                    FOREIGN KEY (doc_id) REFERENCES documents(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id);
                CREATE INDEX IF NOT EXISTS idx_documents_hash ON documents(content_hash);
                """
            )

    def _invalidate_cache(self) -> None:
        self._index_cache = None

    def _get_index(self) -> _CachedIndex:
        with self._lock:
            if self._index_cache is not None:
                return self._index_cache

            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT c.id, c.doc_id, d.filename, c.chunk_index, c.page, c.section, c.text, c.embedding, c.embedding_dim "
                    "FROM chunks c JOIN documents d ON c.doc_id = d.id "
                    "ORDER BY d.created_at DESC, c.chunk_index ASC"
                ).fetchall()

            records: list[_ChunkRecord] = []
            by_dim_indices: dict[int, list[int]] = {}
            by_dim_vecs: dict[int, list[np.ndarray]] = {}
            df: Counter[str] = Counter()
            total_len = 0

            for idx, r in enumerate(rows):
                dim = int(r["embedding_dim"])
                vec = np.frombuffer(r["embedding"], dtype=np.float32).copy()
                toks = _tokenize(r["text"])
                tf = Counter(toks)
                df.update(tf.keys())
                total_len += len(toks)

                records.append(
                    _ChunkRecord(
                        chunk_id=r["id"],
                        doc_id=r["doc_id"],
                        filename=r["filename"],
                        chunk_index=int(r["chunk_index"]),
                        page=int(r["page"]),
                        section=r["section"] or "",
                        text=r["text"],
                        embedding_dim=dim,
                        vec=vec,
                        tf=tf,
                        token_len=len(toks),
                    )
                )
                by_dim_indices.setdefault(dim, []).append(idx)
                by_dim_vecs.setdefault(dim, []).append(vec)

            matrices_by_dim = {
                dim: (np.asarray(indices, dtype=np.int64), np.vstack(vecs))
                for dim, indices in by_dim_indices.items()
                for vecs in [by_dim_vecs[dim]]
            }
            avg_dl = total_len / max(1, len(records))

            self._index_cache = _CachedIndex(
                records=records,
                matrices_by_dim=matrices_by_dim,
                df=df,
                avg_dl=avg_dl,
            )
            return self._index_cache

    def find_by_hash(self, content_hash: str) -> DocumentOut | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, filename, file_type, num_pages, num_chunks, char_count, created_at "
                "FROM documents WHERE content_hash = ? LIMIT 1",
                (content_hash,),
            ).fetchone()
            if not row:
                return None
            return DocumentOut(**dict(row))

    def add_document(
        self,
        filename: str,
        file_type: str,
        content_hash: str,
        num_pages: int,
        chunks: list[ParsedChunk],
        embeddings: list[list[float]],
    ) -> DocumentOut:
        if len(chunks) != len(embeddings):
            raise ValueError("Chunks and embeddings count mismatch.")
        if not chunks:
            raise ValueError("Cannot store a document with zero chunks.")

        doc_id = str(uuid.uuid4())
        created_at = datetime.now(timezone.utc).isoformat()
        char_count = sum(len(c.text) for c in chunks)

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO documents (id, filename, file_type, content_hash, num_pages, num_chunks, char_count, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (doc_id, filename, file_type, content_hash, num_pages, len(chunks), char_count, created_at),
            )
            chunk_rows = []
            for chunk, vec in zip(chunks, embeddings):
                arr = np.asarray(vec, dtype=np.float32)
                norm = float(np.linalg.norm(arr))
                if norm > 0:
                    arr = arr / norm
                chunk_rows.append(
                    (
                        str(uuid.uuid4()),
                        doc_id,
                        chunk.chunk_index,
                        chunk.page,
                        chunk.section,
                        chunk.text,
                        arr.tobytes(),
                        int(arr.shape[0]),
                    )
                )
            conn.executemany(
                """
                INSERT INTO chunks (id, doc_id, chunk_index, page, section, text, embedding, embedding_dim)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                chunk_rows,
            )

        with self._lock:
            self._invalidate_cache()

        return DocumentOut(
            id=doc_id,
            filename=filename,
            file_type=file_type,
            num_pages=num_pages,
            num_chunks=len(chunks),
            char_count=char_count,
            created_at=created_at,
        )

    def list_documents(self) -> list[DocumentOut]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, filename, file_type, num_pages, num_chunks, char_count, created_at "
                "FROM documents ORDER BY created_at DESC"
            ).fetchall()
            return [DocumentOut(**dict(r)) for r in rows]

    def delete_document(self, doc_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
            deleted = cur.rowcount > 0
        if deleted:
            with self._lock:
                self._invalidate_cache()
        return deleted

    def stats(self) -> tuple[int, int]:
        with self._connect() as conn:
            doc_count = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            chunk_count = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            return int(doc_count), int(chunk_count)

    def hybrid_search(
        self,
        query_text: str,
        query_embedding: list[float],
        doc_ids: list[str] | None = None,
        top_k: int = 4,
        dense_weight: float = 0.78,
    ) -> list[RetrievedChunk]:
        """Rank chunks using vectorized cosine similarity + pre-tokenized BM25."""
        index = self._get_index()
        records = index.records
        if not records:
            return []

        q_vec = np.asarray(query_embedding, dtype=np.float32)
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm > 0:
            q_vec = q_vec / q_norm
        q_dim = int(q_vec.shape[0])

        n_total = len(records)
        dense_scores = np.zeros(n_total, dtype=np.float32)
        if q_dim in index.matrices_by_dim:
            dim_indices, matrix = index.matrices_by_dim[q_dim]
            dense_scores[dim_indices] = matrix @ q_vec

        # Filter to selected doc_ids if requested
        if doc_ids:
            allowed = set(doc_ids)
            cand_indices = [i for i, rec in enumerate(records) if rec.doc_id in allowed]
            if not cand_indices:
                return []
        else:
            cand_indices = list(range(n_total))

        cand_arr = np.asarray(cand_indices, dtype=np.int64)
        dense_norm = np.clip((dense_scores[cand_arr] + 1.0) * 0.5, 0.0, 1.0)

        q_tokens = _tokenize(query_text)
        bm25_scores = np.zeros(len(cand_indices), dtype=np.float32)
        if q_tokens:
            k1 = 1.5
            b = 0.75
            avg_dl = max(1.0, index.avg_dl)
            for out_pos, rec_idx in enumerate(cand_indices):
                rec = records[rec_idx]
                if rec.token_len == 0:
                    continue
                score = 0.0
                for term in q_tokens:
                    freq = rec.tf.get(term, 0)
                    if freq == 0:
                        continue
                    df_t = index.df.get(term, 1)
                    idf = math.log(1.0 + (n_total - df_t + 0.5) / (df_t + 0.5))
                    denom = freq + k1 * (1.0 - b + b * (rec.token_len / avg_dl))
                    score += idf * ((freq * (k1 + 1.0)) / max(1e-6, denom))
                bm25_scores[out_pos] = score

        max_bm25 = float(np.max(bm25_scores))
        bm25_norm = bm25_scores / max_bm25 if max_bm25 > 0 else bm25_scores

        combined = dense_weight * dense_norm + (1.0 - dense_weight) * bm25_norm
        top_local = np.argsort(-combined)[:top_k]

        results: list[RetrievedChunk] = []
        for local_idx in top_local:
            rec = records[cand_indices[int(local_idx)]]
            results.append(
                RetrievedChunk(
                    chunk_id=rec.chunk_id,
                    doc_id=rec.doc_id,
                    filename=rec.filename,
                    chunk_index=rec.chunk_index,
                    page=rec.page,
                    section=rec.section,
                    text=rec.text,
                    score=round(float(combined[int(local_idx)]), 4),
                )
            )
        return results

    def sample_representative_chunks(
        self,
        doc_ids: list[str] | None = None,
        limit: int = 12,
    ) -> list[RetrievedChunk]:
        """Evenly sample chunks across selected documents for broad study tools."""
        index = self._get_index()
        records = index.records
        if doc_ids:
            allowed = set(doc_ids)
            records = [r for r in records if r.doc_id in allowed]
        if not records:
            return []

        if len(records) <= limit:
            chosen = records
        else:
            indices = np.linspace(0, len(records) - 1, num=limit, dtype=int)
            seen: set[int] = set()
            chosen = []
            for i in indices:
                ii = int(i)
                if ii not in seen:
                    seen.add(ii)
                    chosen.append(records[ii])

        return [
            RetrievedChunk(
                chunk_id=r.chunk_id,
                doc_id=r.doc_id,
                filename=r.filename,
                chunk_index=r.chunk_index,
                page=r.page,
                section=r.section,
                text=r.text,
                score=1.0,
            )
            for r in chosen
        ]
