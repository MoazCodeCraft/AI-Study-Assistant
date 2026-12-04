"""Gemini Free-Tier RAG client: embeddings, caching, streaming, and grounded generation."""

from __future__ import annotations

import json
import re
import threading
import time
from collections import OrderedDict
from typing import Any, Callable, Iterator, TypeVar

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel

from app.config import Settings
from app.schemas import (
    Citation,
    FlashcardPayload,
    QuizPayload,
    SummaryStructure,
)
from app.store import RetrievedChunk

T = TypeVar("T", bound=BaseModel)
_QUERY_CACHE_MAX = 128


class GeminiConfigError(RuntimeError):
    """Raised when no valid Gemini API key is configured."""


class GeminiQuotaError(RuntimeError):
    """Raised when free-tier rate limits or quotas are exhausted after retries."""


class GeminiServiceUnavailableError(RuntimeError):
    """Raised when Gemini models are temporarily overloaded (503 UNAVAILABLE)."""


def _is_service_unavailable(exc: Exception) -> bool:
    if isinstance(exc, genai_errors.APIError) and getattr(exc, "code", None) == 503:
        return True
    msg = str(exc).lower()
    return "503" in msg or "unavailable" in msg or "high demand" in msg


def _is_model_not_found(exc: Exception) -> bool:
    if isinstance(exc, genai_errors.APIError) and getattr(exc, "code", None) == 404:
        return True
    msg = str(exc).lower()
    return "404" in msg or "not_found" in msg or "is not found" in msg


def _is_rate_limit_error(exc: Exception) -> bool:
    if isinstance(exc, genai_errors.APIError):
        if getattr(exc, "code", None) in {429, 503}:
            return True
    msg = str(exc).lower()
    return any(tok in msg for tok in ("429", "resource_exhausted", "quota", "rate limit", "unavailable", "503", "high demand"))


def _is_thinking_unsupported_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "thinking" in msg and ("not supported" in msg or "invalid" in msg or "unknown" in msg)


def _strip_json_fences(raw: str) -> str:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _format_context(chunks: list[RetrievedChunk]) -> str:
    blocks: list[str] = []
    for i, c in enumerate(chunks, start=1):
        sec_part = f" | Section: {c.section}" if c.section else ""
        blocks.append(
            f"[Source {i}: {c.filename}, p. {c.page}{sec_part}]\n{c.text}"
        )
    return "\n\n---\n\n".join(blocks)


def to_citations(chunks: list[RetrievedChunk]) -> list[Citation]:
    citations: list[Citation] = []
    for c in chunks:
        excerpt = c.text[:260].strip()
        if len(c.text) > 260:
            excerpt += "..."
        citations.append(
            Citation(
                chunk_id=c.chunk_id,
                doc_id=c.doc_id,
                filename=c.filename,
                page=c.page,
                section=c.section,
                score=c.score,
                excerpt=excerpt,
            )
        )
    return citations


def _build_qa_prompts(question: str, chunks: list[RetrievedChunk]) -> tuple[str, str]:
    context = _format_context(chunks)
    system_instruction = (
        "You are an accurate, concise AI Study Assistant. "
        "Answer ONLY using the provided <sources> from the user's uploaded lecture notes and textbooks. "
        "Cite sources inline using the format `[filename, p. X]` right after the claims they support. "
        "If the provided sources do not contain enough information to answer the question, explicitly say: "
        "'I could not find that in your uploaded study materials.' and summarize only what *is* present if helpful. "
        "Never invent facts outside the sources."
    )
    prompt = (
        f"<sources>\n{context}\n</sources>\n\n"
        f"Student question: {question}\n\n"
        "Provide a clear, direct, well-structured answer with inline citations."
    )
    return system_instruction, prompt


class GeminiStudyEngine:
    """Wrapper over google-genai with connection reuse, query caching, low-latency thinking, and streaming."""

    def __init__(self, settings: Settings, client_factory: Callable[[str], Any] | None = None) -> None:
        self.settings = settings
        self._client_factory = client_factory or (lambda key: genai.Client(api_key=key))
        self._clients: dict[str, Any] = {}
        self._no_thinking_models: set[str] = set()
        self._query_cache: OrderedDict[tuple[str, int, str], list[float]] = OrderedDict()
        self._lock = threading.Lock()
        self._last_embed_ts = 0.0

    def _get_client(self, api_key_override: str | None = None) -> Any:
        key = (api_key_override or self.settings.gemini_api_key or "").strip()
        if not key or key == "your_gemini_api_key_here":
            raise GeminiConfigError(
                "Gemini API key is not configured. Set GEMINI_API_KEY in .env or enter your free Google AI Studio key in Settings."
            )
        with self._lock:
            client = self._clients.get(key)
            if client is None:
                client = self._client_factory(key)
                self._clients[key] = client
            return client

    def _candidate_models(self, model_override: str | None = None) -> list[str]:
        primary = (model_override or self.settings.generation_model).strip() or self.settings.generation_model
        seen: set[str] = {primary}
        models = [primary]
        for fb in getattr(self.settings, "fallback_models", ()) or ():
            fb_clean = fb.strip()
            if fb_clean and fb_clean not in seen:
                seen.add(fb_clean)
                models.append(fb_clean)
        return models

    def _with_retry(self, fn: Callable[[], Any], max_attempts: int = 3, base_delay: float = 0.8) -> Any:
        delay = base_delay
        last_exc: Exception | None = None
        for attempt in range(1, max_attempts + 1):
            try:
                return fn()
            except Exception as exc:
                last_exc = exc
                if not _is_rate_limit_error(exc) or attempt == max_attempts:
                    if _is_service_unavailable(exc):
                        raise GeminiServiceUnavailableError(
                            "Gemini is temporarily experiencing high demand (503 UNAVAILABLE). Please try again in a few seconds."
                        ) from exc
                    if _is_rate_limit_error(exc):
                        raise GeminiQuotaError(
                            f"Gemini free-tier rate limit reached after {max_attempts} attempts: {exc}"
                        ) from exc
                    raise
                time.sleep(delay)
                delay = min(delay * 2.0, 8.0)
        raise last_exc  # pragma: no cover

    def _make_config(
        self,
        model: str,
        system_instruction: str,
        temperature: float,
        use_thinking: bool = True,
        response_mime_type: str | None = None,
        response_schema: type[BaseModel] | None = None,
    ) -> types.GenerateContentConfig:
        kwargs: dict[str, Any] = {
            "system_instruction": system_instruction,
            "temperature": temperature,
        }
        if response_mime_type:
            kwargs["response_mime_type"] = response_mime_type
        if response_schema is not None:
            kwargs["response_schema"] = response_schema
        if use_thinking and model not in self._no_thinking_models:
            level = getattr(self.settings, "thinking_level", "MINIMAL") or "MINIMAL"
            if level and level != "THINKING_LEVEL_UNSPECIFIED":
                kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=level)
        return types.GenerateContentConfig(**kwargs)

    def embed_texts(
        self,
        texts: list[str],
        task_type: str = "RETRIEVAL_DOCUMENT",
        api_key_override: str | None = None,
        pace: bool = True,
    ) -> list[list[float]]:
        """Embed texts in free-tier-friendly batches with optional pacing and 429 retry."""
        if not texts:
            return []

        client = self._get_client(api_key_override)
        batch_size = self.settings.embed_batch_size
        all_vectors: list[list[float]] = []

        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]

            if pace:
                elapsed = time.monotonic() - self._last_embed_ts
                if self._last_embed_ts > 0 and elapsed < self.settings.embed_min_interval_sec:
                    time.sleep(self.settings.embed_min_interval_sec - elapsed)

            config = types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=self.settings.embedding_dim,
            )

            response = self._with_retry(
                lambda b=batch, cfg=config: client.models.embed_content(
                    model=self.settings.embedding_model,
                    contents=b,
                    config=cfg,
                )
            )
            if pace:
                self._last_embed_ts = time.monotonic()

            embeddings = getattr(response, "embeddings", None) or []
            if len(embeddings) != len(batch):
                raise RuntimeError(
                    f"Expected {len(batch)} embeddings from Gemini, received {len(embeddings)}."
                )
            for emb in embeddings:
                all_vectors.append(list(emb.values))

        return all_vectors

    def embed_query(self, query: str, api_key_override: str | None = None) -> list[float]:
        """Embed a single query with in-memory LRU caching and no upload pacing delay."""
        norm_q = " ".join(query.strip().lower().split())
        cache_key = (self.settings.embedding_model, self.settings.embedding_dim, norm_q)
        with self._lock:
            cached = self._query_cache.get(cache_key)
            if cached is not None:
                self._query_cache.move_to_end(cache_key)
                return cached

        vectors = self.embed_texts(
            [query],
            task_type="RETRIEVAL_QUERY",
            api_key_override=api_key_override,
            pace=False,
        )
        vec = vectors[0]
        with self._lock:
            self._query_cache[cache_key] = vec
            if len(self._query_cache) > _QUERY_CACHE_MAX:
                self._query_cache.popitem(last=False)
        return vec

    def _call_generate(
        self,
        model: str,
        system_instruction: str,
        prompt: str,
        temperature: float,
        api_key_override: str | None,
        response_mime_type: str | None = None,
        response_schema: type[BaseModel] | None = None,
    ) -> tuple[Any, str]:
        client = self._get_client(api_key_override)
        candidates = self._candidate_models(model)
        last_exc: Exception | None = None

        for idx, candidate in enumerate(candidates):
            has_fallback = idx < len(candidates) - 1
            attempts = 2 if has_fallback else 3
            config = self._make_config(
                model=candidate,
                system_instruction=system_instruction,
                temperature=temperature,
                use_thinking=True,
                response_mime_type=response_mime_type,
                response_schema=response_schema,
            )
            try:
                resp = self._with_retry(
                    lambda m=candidate, cfg=config: client.models.generate_content(
                        model=m,
                        contents=prompt,
                        config=cfg,
                    ),
                    max_attempts=attempts,
                    base_delay=0.5,
                )
                return resp, candidate
            except Exception as exc:
                if _is_thinking_unsupported_error(exc):
                    self._no_thinking_models.add(candidate)
                    fallback_cfg = self._make_config(
                        model=candidate,
                        system_instruction=system_instruction,
                        temperature=temperature,
                        use_thinking=False,
                        response_mime_type=response_mime_type,
                        response_schema=response_schema,
                    )
                    try:
                        resp = self._with_retry(
                            lambda m=candidate, cfg=fallback_cfg: client.models.generate_content(
                                model=m,
                                contents=prompt,
                                config=cfg,
                            ),
                            max_attempts=attempts,
                            base_delay=0.5,
                        )
                        return resp, candidate
                    except Exception as inner_exc:
                        exc = inner_exc

                last_exc = exc
                if has_fallback and (
                    isinstance(exc, (GeminiQuotaError, GeminiServiceUnavailableError))
                    or _is_rate_limit_error(exc)
                    or _is_model_not_found(exc)
                ):
                    continue
                raise

        assert last_exc is not None
        raise last_exc

    def _generate_text(
        self,
        system_instruction: str,
        prompt: str,
        model_override: str | None = None,
        api_key_override: str | None = None,
        temperature: float = 0.2,
    ) -> tuple[str, str]:
        model = (model_override or self.settings.generation_model).strip() or self.settings.generation_model
        response, model_used = self._call_generate(
            model=model,
            system_instruction=system_instruction,
            prompt=prompt,
            temperature=temperature,
            api_key_override=api_key_override,
        )
        text = (getattr(response, "text", None) or "").strip()
        if not text:
            raise RuntimeError("Gemini returned an empty response.")
        return text, model_used

    def _generate_structured(
        self,
        system_instruction: str,
        prompt: str,
        schema: type[T],
        model_override: str | None = None,
        api_key_override: str | None = None,
        temperature: float = 0.25,
    ) -> tuple[T, str]:
        model = (model_override or self.settings.generation_model).strip() or self.settings.generation_model
        response, model_used = self._call_generate(
            model=model,
            system_instruction=system_instruction,
            prompt=prompt,
            temperature=temperature,
            api_key_override=api_key_override,
            response_mime_type="application/json",
            response_schema=schema,
        )
        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, schema):
            return parsed, model_used

        raw_text = _strip_json_fences(getattr(response, "text", None) or "")
        if not raw_text:
            raise RuntimeError("Gemini returned an empty structured response.")
        data = json.loads(raw_text)
        return schema.model_validate(data), model_used

    def answer_question(
        self,
        question: str,
        chunks: list[RetrievedChunk],
        model_override: str | None = None,
        api_key_override: str | None = None,
    ) -> tuple[str, list[Citation], str, bool]:
        if not chunks:
            return (
                "No study materials are available in the selected scope yet. Upload lecture notes or textbook files first.",
                [],
                model_override or self.settings.generation_model,
                False,
            )

        system_instruction, prompt = _build_qa_prompts(question, chunks)
        answer, model_used = self._generate_text(
            system_instruction=system_instruction,
            prompt=prompt,
            model_override=model_override,
            api_key_override=api_key_override,
            temperature=0.15,
        )
        grounded = "could not find that in your uploaded study materials" not in answer.lower()
        return answer, to_citations(chunks), model_used, grounded

    def answer_question_stream(
        self,
        question: str,
        chunks: list[RetrievedChunk],
        model_override: str | None = None,
        api_key_override: str | None = None,
    ) -> tuple[Iterator[str], list[Citation], str]:
        """Stream grounded answer text chunks directly from Gemini with 503/429 model fallback."""
        model = (model_override or self.settings.generation_model).strip() or self.settings.generation_model
        citations = to_citations(chunks)

        if not chunks:
            def _empty() -> Iterator[str]:
                yield "No study materials are available in the selected scope yet. Upload lecture notes or textbook files first."
            return _empty(), [], model

        client = self._get_client(api_key_override)
        system_instruction, prompt = _build_qa_prompts(question, chunks)
        candidates = self._candidate_models(model)

        def _open_and_prime(candidate: str, use_thinking: bool) -> tuple[str | None, Any]:
            cfg = self._make_config(
                model=candidate,
                system_instruction=system_instruction,
                temperature=0.15,
                use_thinking=use_thinking,
            )
            stream_obj = client.models.generate_content_stream(
                model=candidate,
                contents=prompt,
                config=cfg,
            )
            stream_iter = iter(stream_obj)
            for part in stream_iter:
                txt = getattr(part, "text", None)
                if txt:
                    return txt, stream_iter
            return None, stream_iter

        first_text: str | None = None
        rest_iter: Any = None
        chosen_model = model
        last_exc: Exception | None = None

        for idx, candidate in enumerate(candidates):
            has_fallback = idx < len(candidates) - 1
            attempts = 2 if has_fallback else 3
            try:
                first_text, rest_iter = self._with_retry(
                    lambda m=candidate: _open_and_prime(m, use_thinking=True),
                    max_attempts=attempts,
                    base_delay=0.5,
                )
                chosen_model = candidate
                break
            except Exception as exc:
                if _is_thinking_unsupported_error(exc):
                    self._no_thinking_models.add(candidate)
                    try:
                        first_text, rest_iter = self._with_retry(
                            lambda m=candidate: _open_and_prime(m, use_thinking=False),
                            max_attempts=attempts,
                            base_delay=0.5,
                        )
                        chosen_model = candidate
                        break
                    except Exception as inner_exc:
                        exc = inner_exc

                last_exc = exc
                if has_fallback and (
                    isinstance(exc, (GeminiQuotaError, GeminiServiceUnavailableError))
                    or _is_rate_limit_error(exc)
                    or _is_model_not_found(exc)
                ):
                    continue
                raise
        else:
            assert last_exc is not None
            raise last_exc

        def _iter_tokens() -> Iterator[str]:
            if first_text:
                yield first_text
            if rest_iter is not None:
                for part in rest_iter:
                    txt = getattr(part, "text", None)
                    if txt:
                        yield txt

        return _iter_tokens(), citations, chosen_model

    def generate_summary(
        self,
        chunks: list[RetrievedChunk],
        topic: str = "",
        detail_level: str = "standard",
        model_override: str | None = None,
        api_key_override: str | None = None,
    ) -> tuple[SummaryStructure, list[Citation], str]:
        context = _format_context(chunks)
        topic_line = f"Focus specifically on the topic: {topic}." if topic.strip() else "Cover the main material across the provided excerpts."
        detail_guide = {
            "concise": "Keep overview to 2-3 sentences, 4-5 key concepts, and 2-3 short detailed sections.",
            "standard": "Provide a clear 1-paragraph overview, 5-8 key concepts, 3-5 detailed sections, and 4-5 takeaways.",
            "detailed": "Provide a thorough overview, 8-12 key concepts, 5-7 rich detailed sections with formulas/definitions where present, and 5-7 takeaways.",
        }.get(detail_level, "Provide a clear, balanced study summary.")

        system_instruction = (
            "You are an expert AI Study Assistant creating structured study guides strictly grounded in <sources>. "
            "Every concept, definition, and takeaway must come from the provided <sources>. "
            "Include source references like `(filename, p. X)` inside section bodies when appropriate. "
            "Each entry in detailed_sections must be an object with 'heading' and 'content' string fields."
        )
        prompt = (
            f"<sources>\n{context}\n</sources>\n\n"
            f"{topic_line}\n{detail_guide}\n"
            "Return valid JSON matching the requested schema."
        )
        summary, model_used = self._generate_structured(
            system_instruction=system_instruction,
            prompt=prompt,
            schema=SummaryStructure,
            model_override=model_override,
            api_key_override=api_key_override,
            temperature=0.2,
        )
        return summary, to_citations(chunks), model_used

    def generate_quiz(
        self,
        chunks: list[RetrievedChunk],
        num_questions: int = 5,
        difficulty: str = "medium",
        topic: str = "",
        model_override: str | None = None,
        api_key_override: str | None = None,
    ) -> tuple[QuizPayload, list[Citation], str]:
        context = _format_context(chunks)
        topic_line = f"Focus questions on: {topic}." if topic.strip() else "Draw questions across the key concepts in the provided material."
        system_instruction = (
            "You are an AI Study Assistant generating multiple-choice practice quizzes strictly grounded in <sources>. "
            "Each question must have exactly 4 plausible options, a 0-based correct_index (0-3), "
            "a clear explanation grounded in the sources, and a short source_hint like 'filename, p. X'."
        )
        prompt = (
            f"<sources>\n{context}\n</sources>\n\n"
            f"Create {num_questions} {difficulty}-difficulty multiple-choice questions. {topic_line}\n"
            "Number question ids sequentially starting at 1."
        )
        quiz, model_used = self._generate_structured(
            system_instruction=system_instruction,
            prompt=prompt,
            schema=QuizPayload,
            model_override=model_override,
            api_key_override=api_key_override,
            temperature=0.3,
        )
        return quiz, to_citations(chunks), model_used

    def generate_flashcards(
        self,
        chunks: list[RetrievedChunk],
        num_cards: int = 8,
        topic: str = "",
        model_override: str | None = None,
        api_key_override: str | None = None,
    ) -> tuple[FlashcardPayload, list[Citation], str]:
        context = _format_context(chunks)
        topic_line = f"Focus flashcards on: {topic}." if topic.strip() else "Cover the most important terms, concepts, and relationships in the material."
        system_instruction = (
            "You are an AI Study Assistant creating active-recall flashcards strictly grounded in <sources>. "
            "Each card must have a concise question/term on the 'front', a clear accurate answer on the 'back', "
            "an optional brief memory 'hint', and a 'source_hint' like 'filename, p. X'."
        )
        prompt = (
            f"<sources>\n{context}\n</sources>\n\n"
            f"Generate {num_cards} high-yield study flashcards. {topic_line}\n"
            "Number card ids sequentially starting at 1."
        )
        deck, model_used = self._generate_structured(
            system_instruction=system_instruction,
            prompt=prompt,
            schema=FlashcardPayload,
            model_override=model_override,
            api_key_override=api_key_override,
            temperature=0.25,
        )
        return deck, to_citations(chunks), model_used

    def list_available_models(self, api_key_override: str | None = None) -> list[str]:
        """Query Gemini API for available text-generation models (best-effort)."""
        client = self._get_client(api_key_override)
        models: list[str] = []
        for m in client.models.list():
            name = getattr(m, "name", "") or ""
            if name.startswith("models/"):
                name = name[len("models/") :]
            actions = getattr(m, "supported_actions", None) or []
            if "gemini" in name and (not actions or "generateContent" in actions) and "embedding" not in name:
                models.append(name)
        return sorted(set(models))
