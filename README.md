# AI Study Assistant (Gemini Free-Tier RAG)

Upload lecture notes and textbooks (`.pdf`, `.docx`, `.txt`, `.md`) and generate **grounded answers with page citations**, **structured study summaries**, **interactive practice quizzes**, and **active-recall flashcards** using the **Gemini API Free Tier**.

## Features

- **100% Free-Tier Ready**: Uses `google-genai` with free-tier-eligible models (`gemini-3.5-flash` + `gemini-embedding-001` at 768 MRL dimensions), batched embeddings, configurable pacing, automatic HTTP 429 exponential backoff, and SHA-256 upload deduplication so you don't re-spend quota on duplicate files.
- **Zero-Native-Build Local Vector Store**: Persistent SQLite + NumPy store (`data/study_assistant.db`) combining **dense cosine similarity** and **BM25 lexical scoring** (Hybrid RAG).
- **4 Study Modes in One Workspace**:
  - **Ask & Verify**: Grounded Q&A with inline `[filename, p. X]` citations and expandable source excerpts.
  - **Summaries**: Concise, standard, or detailed study guides with key concepts, section breakdowns, and Markdown export.
  - **Practice Quiz**: Interactive multiple-choice quizzes with instant grading, grounded explanations, and source hints.
  - **Flashcards**: 3D flip-card deck with optional hints, mastery tracking, and source references.

## Quick Start

1. **Get a free Gemini API key** (no credit card required) from [Google AI Studio](https://aistudio.google.com/apikey).

2. **Activate the virtual environment & configure `.env`** (or enter your key directly in the web UI):
   ```powershell
   copy .env.example .env
   # Edit .env and set GEMINI_API_KEY=your_key
   ```

3. **Run the app**:
   ```powershell
   .\.venv\Scripts\python run.py
   ```
   Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.

## Run Tests

```powershell
.\.venv\Scripts\python -m pytest -v
```
