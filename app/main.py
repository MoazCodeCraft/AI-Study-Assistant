"""FastAPI application for the Gemini Free-Tier AI Study Assistant."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator

from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.config import BASE_DIR, Settings
from app.gemini_rag import (
    GeminiConfigError,
    GeminiQuotaError,
    GeminiServiceUnavailableError,
    GeminiStudyEngine,
)
from app.ingest import chunk_segments, compute_sha256, extract_segments
from app.schemas import (
    AskRequest,
    AskResponse,
    DocumentOut,
    FlashcardRequest,
    FlashcardResponse,
    HealthResponse,
    QuizRequest,
    QuizResponse,
    SummaryRequest,
    SummaryResponse,
)
from app.store import RetrievedChunk, StudyVectorStore

MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB
DEFAULT_FREE_TIER_MODELS = [
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3-flash-preview",
]


def _select_study_chunks(
    store: StudyVectorStore,
    engine: GeminiStudyEngine,
    doc_ids: list[str] | None,
    topic: str,
    limit: int,
    api_key: str | None,
) -> list[RetrievedChunk]:
    """Retrieve topic-relevant chunks via hybrid search, or sample evenly across documents."""
    cleaned_topic = topic.strip()
    if cleaned_topic:
        q_vec = engine.embed_query(cleaned_topic, api_key_override=api_key)
        return store.hybrid_search(
            query_text=cleaned_topic,
            query_embedding=q_vec,
            doc_ids=doc_ids,
            top_k=limit,
        )
    return store.sample_representative_chunks(doc_ids=doc_ids, limit=limit)


def _handle_gemini_error(exc: Exception) -> HTTPException:
    if isinstance(exc, GeminiConfigError):
        return HTTPException(status_code=400, detail=str(exc))
    if isinstance(exc, GeminiServiceUnavailableError):
        return HTTPException(status_code=503, detail=str(exc))
    if isinstance(exc, GeminiQuotaError):
        return HTTPException(status_code=429, detail=str(exc))
    if isinstance(exc, ValueError):
        return HTTPException(status_code=400, detail=str(exc))
    return HTTPException(status_code=500, detail=f"Generation failed: {exc}")


def create_app(
    settings: Settings | None = None,
    store: StudyVectorStore | None = None,
    engine: GeminiStudyEngine | None = None,
) -> FastAPI:
    cfg = settings or Settings.from_env()
    vec_store = store or StudyVectorStore(cfg.database_path)
    rag_engine = engine or GeminiStudyEngine(cfg)

    api = FastAPI(
        title="AI Study Assistant (Gemini Free-Tier RAG)",
        version="1.0.0",
        description="Upload lecture notes and textbooks; generate grounded answers, summaries, quizzes, and flashcards.",
    )

    api.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    static_dir = BASE_DIR / "static"
    if static_dir.exists():
        api.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    @api.get("/", include_in_schema=False)
    def serve_index() -> FileResponse:
        index_path = Path(static_dir) / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="Frontend assets not found.")
        return FileResponse(index_path)

    @api.get("/api/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        doc_count, chunk_count = vec_store.stats()
        configured = bool(cfg.gemini_api_key and cfg.gemini_api_key != "your_gemini_api_key_here")
        return HealthResponse(
            status="ok",
            api_key_configured=configured,
            generation_model=cfg.generation_model,
            embedding_model=cfg.embedding_model,
            embedding_dim=cfg.embedding_dim,
            document_count=doc_count,
            chunk_count=chunk_count,
        )

    @api.get("/api/models")
    def list_models(x_gemini_api_key: str | None = Header(default=None)) -> dict[str, Any]:
        try:
            models = rag_engine.list_available_models(api_key_override=x_gemini_api_key)
            if not models:
                models = list(DEFAULT_FREE_TIER_MODELS)
            return {"models": models, "default": cfg.generation_model, "source": "live"}
        except Exception:
            return {"models": list(DEFAULT_FREE_TIER_MODELS), "default": cfg.generation_model, "source": "preset"}

    @api.get("/api/documents", response_model=list[DocumentOut])
    def list_documents() -> list[DocumentOut]:
        return vec_store.list_documents()

    @api.post("/api/documents/upload")
    async def upload_document(
        file: UploadFile = File(...),
        x_gemini_api_key: str | None = Header(default=None),
    ) -> dict[str, Any]:
        filename = file.filename or "untitled.txt"
        data = await file.read()
        if not data:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=400, detail="File exceeds 25 MB limit.")

        content_hash = compute_sha256(data)
        existing = vec_store.find_by_hash(content_hash)
        if existing is not None:
            return {"document": existing.model_dump(), "deduplicated": True}

        try:
            file_type, segments = extract_segments(filename, data)
            chunks = chunk_segments(
                segments,
                chunk_size=cfg.chunk_size_chars,
                overlap=cfg.chunk_overlap_chars,
            )
            if not chunks:
                raise ValueError("No text chunks could be produced from this file.")

            embeddings = rag_engine.embed_texts(
                [c.text for c in chunks],
                task_type="RETRIEVAL_DOCUMENT",
                api_key_override=x_gemini_api_key,
            )
            doc = vec_store.add_document(
                filename=filename,
                file_type=file_type,
                content_hash=content_hash,
                num_pages=len(segments),
                chunks=chunks,
                embeddings=embeddings,
            )
            return {"document": doc.model_dump(), "deduplicated": False}
        except (GeminiConfigError, GeminiQuotaError, ValueError) as exc:
            raise _handle_gemini_error(exc) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Failed to process document: {exc}") from exc

    @api.delete("/api/documents/{doc_id}")
    def delete_document(doc_id: str) -> dict[str, bool]:
        deleted = vec_store.delete_document(doc_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Document not found.")
        return {"deleted": True}

    @api.post("/api/ask", response_model=AskResponse)
    def ask_question(
        payload: AskRequest,
        x_gemini_api_key: str | None = Header(default=None),
    ) -> AskResponse:
        doc_count, _ = vec_store.stats()
        if doc_count == 0:
            raise HTTPException(status_code=400, detail="Upload at least one study document before asking questions.")
        try:
            top_k = payload.top_k or cfg.top_k_chunks
            q_vec = rag_engine.embed_query(payload.question, api_key_override=x_gemini_api_key)
            chunks = vec_store.hybrid_search(
                query_text=payload.question,
                query_embedding=q_vec,
                doc_ids=payload.doc_ids,
                top_k=top_k,
            )
            answer, citations, model_used, grounded = rag_engine.answer_question(
                question=payload.question,
                chunks=chunks,
                model_override=payload.model,
                api_key_override=x_gemini_api_key,
            )
            return AskResponse(
                answer=answer,
                citations=citations,
                model_used=model_used,
                grounded=grounded,
            )
        except Exception as exc:
            raise _handle_gemini_error(exc) from exc

    @api.post("/api/ask/stream")
    def ask_question_stream(
        payload: AskRequest,
        x_gemini_api_key: str | None = Header(default=None),
    ) -> StreamingResponse:
        doc_count, _ = vec_store.stats()
        if doc_count == 0:
            raise HTTPException(status_code=400, detail="Upload at least one study document before asking questions.")
        try:
            top_k = payload.top_k or cfg.top_k_chunks
            q_vec = rag_engine.embed_query(payload.question, api_key_override=x_gemini_api_key)
            chunks = vec_store.hybrid_search(
                query_text=payload.question,
                query_embedding=q_vec,
                doc_ids=payload.doc_ids,
                top_k=top_k,
            )
            token_iter, citations, model_used = rag_engine.answer_question_stream(
                question=payload.question,
                chunks=chunks,
                model_override=payload.model,
                api_key_override=x_gemini_api_key,
            )
        except Exception as exc:
            raise _handle_gemini_error(exc) from exc

        def _sse_events() -> Iterator[str]:
            meta_payload = {
                "model_used": model_used,
                "citations": [c.model_dump() for c in citations],
            }
            yield f"event: meta\ndata: {json.dumps(meta_payload)}\n\n"
            parts: list[str] = []
            try:
                for delta in token_iter:
                    parts.append(delta)
                    yield f"event: delta\ndata: {json.dumps({'text': delta})}\n\n"
                full_text = "".join(parts).strip()
                grounded = bool(chunks) and "could not find that in your uploaded study materials" not in full_text.lower()
                yield f"event: done\ndata: {json.dumps({'grounded': grounded})}\n\n"
            except Exception as exc:
                yield f"event: error\ndata: {json.dumps({'detail': str(exc)})}\n\n"

        return StreamingResponse(
            _sse_events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @api.post("/api/summary", response_model=SummaryResponse)
    def create_summary(
        payload: SummaryRequest,
        x_gemini_api_key: str | None = Header(default=None),
    ) -> SummaryResponse:
        doc_count, _ = vec_store.stats()
        if doc_count == 0:
            raise HTTPException(status_code=400, detail="Upload at least one study document first.")
        try:
            chunks = _select_study_chunks(
                vec_store,
                rag_engine,
                payload.doc_ids,
                payload.topic,
                limit=14,
                api_key=x_gemini_api_key,
            )
            if not chunks:
                raise HTTPException(status_code=404, detail="No matching document chunks found.")
            summary, citations, model_used = rag_engine.generate_summary(
                chunks=chunks,
                topic=payload.topic,
                detail_level=payload.detail_level,
                model_override=payload.model,
                api_key_override=x_gemini_api_key,
            )
            return SummaryResponse(summary=summary, citations=citations, model_used=model_used)
        except HTTPException:
            raise
        except Exception as exc:
            raise _handle_gemini_error(exc) from exc

    @api.post("/api/quiz", response_model=QuizResponse)
    def create_quiz(
        payload: QuizRequest,
        x_gemini_api_key: str | None = Header(default=None),
    ) -> QuizResponse:
        doc_count, _ = vec_store.stats()
        if doc_count == 0:
            raise HTTPException(status_code=400, detail="Upload at least one study document first.")
        try:
            chunks = _select_study_chunks(
                vec_store,
                rag_engine,
                payload.doc_ids,
                payload.topic,
                limit=14,
                api_key=x_gemini_api_key,
            )
            if not chunks:
                raise HTTPException(status_code=404, detail="No matching document chunks found.")
            quiz, citations, model_used = rag_engine.generate_quiz(
                chunks=chunks,
                num_questions=payload.num_questions,
                difficulty=payload.difficulty,
                topic=payload.topic,
                model_override=payload.model,
                api_key_override=x_gemini_api_key,
            )
            return QuizResponse(quiz=quiz, citations=citations, model_used=model_used)
        except HTTPException:
            raise
        except Exception as exc:
            raise _handle_gemini_error(exc) from exc

    @api.post("/api/flashcards", response_model=FlashcardResponse)
    def create_flashcards(
        payload: FlashcardRequest,
        x_gemini_api_key: str | None = Header(default=None),
    ) -> FlashcardResponse:
        doc_count, _ = vec_store.stats()
        if doc_count == 0:
            raise HTTPException(status_code=400, detail="Upload at least one study document first.")
        try:
            chunks = _select_study_chunks(
                vec_store,
                rag_engine,
                payload.doc_ids,
                payload.topic,
                limit=14,
                api_key=x_gemini_api_key,
            )
            if not chunks:
                raise HTTPException(status_code=404, detail="No matching document chunks found.")
            deck, citations, model_used = rag_engine.generate_flashcards(
                chunks=chunks,
                num_cards=payload.num_cards,
                topic=payload.topic,
                model_override=payload.model,
                api_key_override=x_gemini_api_key,
            )
            return FlashcardResponse(deck=deck, citations=citations, model_used=model_used)
        except HTTPException:
            raise
        except Exception as exc:
            raise _handle_gemini_error(exc) from exc

    return api


app = create_app()
