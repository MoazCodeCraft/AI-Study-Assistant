"""End-to-end API tests using TestClient and a deterministic mock Gemini client."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from app.config import Settings
from app.gemini_rag import GeminiStudyEngine
from app.main import create_app
from app.schemas import FlashcardPayload, QuizPayload, SummaryStructure
from app.store import StudyVectorStore


class _FakeModels:
    def __init__(self) -> None:
        self.embed_calls = 0

    def embed_content(self, model: str, contents, config=None):
        self.embed_calls += 1
        items = contents if isinstance(contents, list) else [contents]
        vectors = []
        for text in items:
            t = text.lower()
            v = [
                1.0 if "gradient" in t or "backprop" in t else 0.1,
                1.0 if "attention" in t or "transformer" in t else 0.1,
                0.2,
                0.2,
            ]
            vectors.append(SimpleNamespace(values=v))
        return SimpleNamespace(embeddings=vectors)

    def generate_content(self, model: str, contents: str, config=None):
        schema = getattr(config, "response_schema", None)
        if schema is SummaryStructure:
            parsed = SummaryStructure(
                title="ML Study Guide",
                overview="Covers gradient descent and transformers.",
                key_concepts=["Gradient Descent", "Self-Attention"],
                detailed_sections=[
                    {"heading": "Optimization", "content": "Gradient descent minimizes loss (notes.md, p. 1)."}
                ],
                study_takeaways=["Check learning rates carefully."],
            )
            return SimpleNamespace(parsed=parsed, text=parsed.model_dump_json())

        if schema is QuizPayload:
            parsed = QuizPayload(
                title="ML Practice Quiz",
                questions=[
                    {
                        "id": 1,
                        "question": "What does gradient descent minimize?",
                        "options": ["Loss function", "Batch size", "Vocabulary", "Learning rate"],
                        "correct_index": 0,
                        "explanation": "Gradient descent iteratively minimizes the loss function.",
                        "source_hint": "notes.md, p. 1",
                    }
                ],
            )
            return SimpleNamespace(parsed=parsed, text=parsed.model_dump_json())

        if schema is FlashcardPayload:
            parsed = FlashcardPayload(
                title="ML Flashcards",
                cards=[
                    {
                        "id": 1,
                        "front": "What is Gradient Descent?",
                        "back": "An iterative optimization algorithm that updates parameters opposite the gradient.",
                        "hint": "Follows steepest descent",
                        "source_hint": "notes.md, p. 1",
                    }
                ],
            )
            return SimpleNamespace(parsed=parsed, text=parsed.model_dump_json())

        return SimpleNamespace(
            text="Gradient descent updates parameters in the opposite direction of the gradient [notes.md, p. 1]."
        )

    def generate_content_stream(self, model: str, contents: str, config=None):
        yield SimpleNamespace(text="Gradient descent updates parameters ")
        yield SimpleNamespace(text="opposite the gradient [notes.md, p. 1].")

    def list(self):
        return [SimpleNamespace(name="models/gemini-3.5-flash", supported_actions=["generateContent"])]


class _FakeClient:
    def __init__(self, api_key: str) -> None:
        self.api_key = api_key
        self.models = _FakeModels()


def _make_test_client(tmp_path: Path) -> tuple[TestClient, _FakeClient]:
    cfg = Settings(
        gemini_api_key="test-key",
        generation_model="gemini-3.5-flash",
        embedding_model="gemini-embedding-001",
        embedding_dim=4,
        embed_batch_size=10,
        embed_min_interval_sec=0.0,
        chunk_size_chars=500,
        chunk_overlap_chars=50,
        top_k_chunks=4,
        thinking_level="MINIMAL",
        database_path=tmp_path / "api_test.db",
    )
    fake_client = _FakeClient("test-key")
    store = StudyVectorStore(cfg.database_path)
    engine = GeminiStudyEngine(cfg, client_factory=lambda key: fake_client)
    app = create_app(settings=cfg, store=store, engine=engine)
    return TestClient(app), fake_client


def test_full_study_assistant_flow(tmp_path: Path):
    client, fake_client = _make_test_client(tmp_path)

    # 1. Health & UI
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "AI Study Assistant" in r_home.text

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["api_key_configured"] is True

    # 2. Upload + deduplication
    note_bytes = b"# Optimization\n\nGradient descent updates weights using the negative gradient of the loss.\n"
    r_up = client.post(
        "/api/documents/upload",
        files={"file": ("notes.md", note_bytes, "text/markdown")},
    )
    assert r_up.status_code == 200
    up_data = r_up.json()
    assert up_data["deduplicated"] is False
    doc_id = up_data["document"]["id"]

    r_dup = client.post(
        "/api/documents/upload",
        files={"file": ("notes.md", note_bytes, "text/markdown")},
    )
    assert r_dup.status_code == 200
    assert r_dup.json()["deduplicated"] is True

    # 3. Ask Q&A + Streaming + Query embedding cache
    r_ask = client.post("/api/ask", json={"question": "How does gradient descent work?"})
    assert r_ask.status_code == 200
    ask_data = r_ask.json()
    assert ask_data["grounded"] is True
    assert len(ask_data["citations"]) >= 1
    assert ask_data["citations"][0]["filename"] == "notes.md"

    embeds_before_stream = fake_client.models.embed_calls
    r_stream = client.post("/api/ask/stream", json={"question": "How does gradient descent work?"})
    assert r_stream.status_code == 200
    assert "event: meta" in r_stream.text
    assert "event: delta" in r_stream.text
    assert "event: done" in r_stream.text
    assert fake_client.models.embed_calls == embeds_before_stream  # served from query cache

    # 4. Summary
    r_sum = client.post("/api/summary", json={"detail_level": "standard"})
    assert r_sum.status_code == 200
    assert r_sum.json()["summary"]["title"] == "ML Study Guide"

    # 5. Quiz
    r_quiz = client.post("/api/quiz", json={"num_questions": 1, "difficulty": "medium"})
    assert r_quiz.status_code == 200
    assert len(r_quiz.json()["quiz"]["questions"]) == 1

    # 6. Flashcards
    r_flash = client.post("/api/flashcards", json={"num_cards": 1})
    assert r_flash.status_code == 200
    assert len(r_flash.json()["deck"]["cards"]) == 1

    # 7. Delete
    r_del = client.delete(f"/api/documents/{doc_id}")
    assert r_del.status_code == 200
    assert client.get("/api/documents").json() == []


def test_503_automatic_model_fallback(tmp_path: Path):
    class _OverloadedPrimaryModels(_FakeModels):
        def generate_content_stream(self, model: str, contents: str, config=None):
            if model == "gemini-3.5-flash":
                raise RuntimeError("503 UNAVAILABLE. This model is currently experiencing high demand.")
            yield SimpleNamespace(text="Fallback answer [notes.md, p. 1].")

    class _OverloadedClient:
        def __init__(self, api_key: str) -> None:
            self.models = _OverloadedPrimaryModels()

    cfg = Settings(
        gemini_api_key="test-key",
        generation_model="gemini-3.5-flash",
        embedding_model="gemini-embedding-001",
        embedding_dim=4,
        embed_batch_size=10,
        embed_min_interval_sec=0.0,
        chunk_size_chars=500,
        chunk_overlap_chars=50,
        top_k_chunks=4,
        thinking_level="MINIMAL",
        database_path=tmp_path / "fallback_test.db",
        fallback_models=("gemini-3.5-flash-lite",),
    )
    store = StudyVectorStore(cfg.database_path)
    engine = GeminiStudyEngine(cfg, client_factory=lambda key: _OverloadedClient(key))
    client = TestClient(create_app(settings=cfg, store=store, engine=engine))

    client.post(
        "/api/documents/upload",
        files={"file": ("notes.md", b"# Gradient\n\nGradient descent minimizes loss.", "text/markdown")},
    )
    r_stream = client.post("/api/ask/stream", json={"question": "What does gradient descent minimize?"})
    assert r_stream.status_code == 200
    assert "gemini-3.5-flash-lite" in r_stream.text
    assert "Fallback answer" in r_stream.text
