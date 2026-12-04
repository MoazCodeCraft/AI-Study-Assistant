"""Application configuration loaded from environment variables and `.env`."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def _int_env(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _float_env(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    """Runtime settings tuned for the Gemini API free tier."""

    gemini_api_key: str
    generation_model: str
    embedding_model: str
    embedding_dim: int
    embed_batch_size: int
    embed_min_interval_sec: float
    chunk_size_chars: int
    chunk_overlap_chars: int
    top_k_chunks: int
    thinking_level: str
    database_path: Path
    fallback_models: tuple[str, ...] = (
        "gemini-3.5-flash-lite",
        "gemini-3-flash-preview",
        "gemini-2.5-flash-lite",
    )

    @classmethod
    def from_env(cls) -> "Settings":
        db_rel = os.getenv("DATABASE_PATH", "data/study_assistant.db").strip() or "data/study_assistant.db"
        db_path = Path(db_rel)
        if not db_path.is_absolute():
            db_path = BASE_DIR / db_path
        thinking = os.getenv("GEMINI_THINKING_LEVEL", "MINIMAL").strip().upper() or "MINIMAL"
        raw_fallbacks = os.getenv(
            "GEMINI_FALLBACK_MODELS",
            "gemini-3.5-flash-lite,gemini-3-flash-preview,gemini-2.5-flash-lite",
        )
        fallbacks = tuple(m.strip() for m in raw_fallbacks.split(",") if m.strip())
        return cls(
            gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
            generation_model=os.getenv("GEMINI_GENERATION_MODEL", "gemini-3.5-flash").strip()
            or "gemini-3.5-flash",
            embedding_model=os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001").strip()
            or "gemini-embedding-001",
            embedding_dim=_int_env("GEMINI_EMBEDDING_DIM", 768),
            embed_batch_size=max(1, _int_env("EMBED_BATCH_SIZE", 20)),
            embed_min_interval_sec=max(0.0, _float_env("EMBED_MIN_INTERVAL_SEC", 0.7)),
            chunk_size_chars=max(300, _int_env("CHUNK_SIZE_CHARS", 1400)),
            chunk_overlap_chars=max(0, _int_env("CHUNK_OVERLAP_CHARS", 220)),
            top_k_chunks=max(1, _int_env("TOP_K_CHUNKS", 4)),
            thinking_level=thinking,
            database_path=db_path,
            fallback_models=fallbacks,
        )
