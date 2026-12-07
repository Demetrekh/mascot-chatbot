# Mascot Talk Agent (MVP)

Real-time talking mascot. Goal of this MVP: validate the pipeline and **voice ↔ avatar sync**.

## Architecture
Mic audio → STT → LLM (streaming text + emotion) → TTS (streaming audio) → browser → Rive avatar

- **Backend (Python, `app/`)**: FastAPI. Single WebSocket `/talk` (`app/routers/talk.py`, protocol in its docstring):
  client sends utterance audio + control JSON; server streams transcript, emotion, TTS audio (per sentence), turn_end.
- **VAD**: Silero in the browser (`@ricky0123/vad-web`); only speech is sent. Enables barge-in (`interrupt`).
- **STT**: faster-whisper (local). Not final.
- **LLM**: LangChain/LangGraph via OpenRouter (`ChatOpenRouter`, fallback `ChatOpenAI` with OpenRouter base_url).
  Model returns reply text **and an emotion label** per turn.
- **TTS**: Kokoro (cheap, local). Needs `espeak-ng` installed on the system.
- **Memory/RAG**: Qdrant (`qdrant-client`).
- **Frontend (`frontend/`, planned)**: Rive `.riv` avatar (`@rive-app/canvas`) + `wawa-lipsync` (npm).
  Lip sync runs in the browser on the audio actually being played → visemes drive Rive state machine inputs;
  emotion tag drives an emotion input. JS deps go in `frontend/package.json`, never `pyproject.toml`.

## Principles
- Streaming end-to-end; minimize time-to-first-audio.
- Sync is derived from played audio, not from server timing guesses.
- MVP scope: prefer simple and working over abstract and extensible.

## Dev
- Python 3.11–3.12 (Kokoro/torch constraint). Deps in `pyproject.toml`; install with `uv sync`.
- Secrets in `.env` (gitignored). Don't read or print it.
- Lint: `ruff check . && ruff format .` · Tests: `pytest`

## Current status
- [x] .gitignore, pyproject.toml
- [x] Backend WebSocket skeleton (`/talk`)
- [ ] STT → LLM → TTS streaming loop
- [ ] Frontend Rive + wawa-lipsync
- [ ] Emotion output → Rive inputs

## Maintaining this file
Update CLAUDE.md when a **durable** fact changes: architecture, a stack choice, a key decision and its reason,
a new command, or a status item. Keep it short (aim < 80 lines):
- Edit or replace existing lines rather than appending; delete what's no longer true.
- One line per fact. No code dumps, changelogs, or per-session notes. Git history covers those.
- Don't duplicate what's obvious from the code or `pyproject.toml`.
