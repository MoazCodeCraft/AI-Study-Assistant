"""Pydantic schemas for API requests, responses, and structured Gemini outputs."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


class DocumentOut(BaseModel):
    id: str
    filename: str
    file_type: str
    num_pages: int
    num_chunks: int
    char_count: int
    created_at: str


class Citation(BaseModel):
    chunk_id: str
    doc_id: str
    filename: str
    page: int
    section: str = ""
    score: float
    excerpt: str


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000)
    doc_ids: list[str] | None = None
    top_k: int | None = Field(default=None, ge=1, le=20)
    model: str | None = None


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]
    model_used: str
    grounded: bool


class SummaryRequest(BaseModel):
    doc_ids: list[str] | None = None
    topic: str = ""
    detail_level: Literal["concise", "standard", "detailed"] = "standard"
    model: str | None = None


class SummarySection(BaseModel):
    heading: str
    content: str


class SummaryStructure(BaseModel):
    title: str
    overview: str
    key_concepts: list[str]
    detailed_sections: list[SummarySection]
    study_takeaways: list[str]


class SummaryResponse(BaseModel):
    summary: SummaryStructure
    citations: list[Citation]
    model_used: str


class QuizRequest(BaseModel):
    doc_ids: list[str] | None = None
    topic: str = ""
    num_questions: int = Field(default=5, ge=1, le=15)
    difficulty: Literal["easy", "medium", "hard"] = "medium"
    model: str | None = None


class QuizQuestion(BaseModel):
    id: int
    question: str
    options: list[str] = Field(..., min_length=4, max_length=4)
    correct_index: int = Field(..., ge=0, le=3)
    explanation: str
    source_hint: str


class QuizPayload(BaseModel):
    title: str
    questions: list[QuizQuestion]


class QuizResponse(BaseModel):
    quiz: QuizPayload
    citations: list[Citation]
    model_used: str


class FlashcardRequest(BaseModel):
    doc_ids: list[str] | None = None
    topic: str = ""
    num_cards: int = Field(default=8, ge=1, le=20)
    model: str | None = None


class FlashcardItem(BaseModel):
    id: int
    front: str
    back: str
    hint: str = ""
    source_hint: str = ""


class FlashcardPayload(BaseModel):
    title: str
    cards: list[FlashcardItem]


class FlashcardResponse(BaseModel):
    deck: FlashcardPayload
    citations: list[Citation]
    model_used: str


class HealthResponse(BaseModel):
    status: str
    api_key_configured: bool
    generation_model: str
    embedding_model: str
    embedding_dim: int
    document_count: int
    chunk_count: int
