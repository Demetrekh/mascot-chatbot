# Mascot Talk Agent (MVP)

Real-time talking mascot. Goal of this MVP: validate the pipeline and **voice ↔ avatar sync**.

## Architecture
Mic audio → STT → LLM (streaming text + emotion) → TTS (streaming audio) → browser → Rive avatar

- **Backend (Python, `app/`)**: FastAPI. Single WebSocket `/talk` (`app/routers/talk.py`, protocol in its docstring):
  client sends speech_start / audio chunks / speech_end (or speech_cancel) / interrupt; server streams transcript,
  emotion, reply text, TTS audio (planned), turn_end. Reply runs as a task; `interrupt` cancels it.
- **VAD**: Silero in the browser (`@ricky0123/vad-web`), built by a teammate; streams speech to `/talk`.
  Input audio contract: PCM16, 16 kHz, mono. Turn-taking = Silero probability **+ loudness gate**
  (adaptive noise floor + margin) in `processFrame()`, so distant voices don't trigger; needs AGC off.
  Server drops hallucinated transcripts ("Thank you.") via `app/services/stt/filters.py`.
  `SPEAKER_LOCK` (`app/services/speaker/`): voiceprint (sherpa-onnx + CAM++, memory only)
  from speech only (Silero cuts silence); first real utterance >= 0.7 s enrolls, provisional until 3 s;
  noise never enrolls; other voices dropped like noise; "Reset voice". Diagnose: `scripts/speaker_scores.py`.
  Local STT: voice checked before transcribing; hosted: in parallel, other voices not awaited; early
  check at 1.5 s stops turn checks. Barge-in (interrupt) not gated yet. `app.main` logs event-loop lag.
- **STT**: switchable via `STT_PROVIDER` in `.env` (`app/config.py`, `app/services/stt/`): `faster_whisper`
  (default, transcribes on speech_end), `vosk` (streaming partials), `parakeet` (NVIDIA Parakeet
  TDT via `onnx-asr`, no 30 s window), `openrouter` (hosted whisper-large-v3-turbo, very cheap; no
  model lock; on failure `STT_OPENROUTER_FALLBACK` local model, cooldown before retry;
  `STT_OPENROUTER_LANGUAGE_MODELS` JSON {"ka": "<model>"}: model per language, turbo is weak on rare ones) or `hybrid` (Vosk live + `STT_HYBRID_FINAL` whisper|parakeet|openrouter).
  Compare models: `STT_SAVE_AUDIO=true` → fix `recordings/*.txt` → `scripts/bench_stt.py`. Free/local; models in `models/`. The bot's last reply is
  passed as session `context` (Whisper `initial_prompt`) to bias recognition.
  Batch providers can emit partials (`STT_PARTIALS=true`: background re-transcription, fast mode).
  New provider: batch model → subclass `BatchSTT` (implement `transcribe`); streaming model → subclass
  `STT` + own `STTSession`. Then add an enum value + a case in `get_stt()`.
- **LLM** (`app/services/llm/`): `create_agent` + `ChatOpenRouter`, streamed with `stream_mode="messages"`
  (model node only). Memory: `InMemorySaver`, one thread per WebSocket connection. Emotion = leading
  `<emotion>X</emotion>` tag parsed from the stream (not structured output: that would block streaming).
  Before it, `<heard>…</heard>` = transcript with misheard words fixed (same call, ~no extra delay);
  sent as `transcript_corrected` after the raw final transcript, which is shown first.
  Language per connection: frontend dropdown → `set_language` (code or `auto`; default `STT_LANGUAGE`)
  → STT language + system prompt built per request (`dynamic_prompt` + `ReplyContext`; memory kept on switch).
  Emotion set in `emotion.py` is a placeholder until the Rive state machine is designed.
  `LLM_PROVIDER=echo`: offline stand-in (streams "You said: …", cycles emotions) for frontend testing.
- **Turn detection** (`app/services/turn/`, `TURN_DETECTOR=true`): during speech, audio is queued in
  `TURN_WINDOW_MS` windows (no loss); after each, the utterance so far is transcribed and the
  detect_sentence agent (`create_agent` + `ChatOpenRouter`, streamed, decides on first token) says
  COMPLETE/INCOMPLETE. COMPLETE → `turn_detected` + reply before VAD speech_end. Echo → heuristic.
  Batch STT decodes one at a time (`BatchSTT.run` lock; stale jobs skipped); on speech_end a turn
  check covering the audio is reused. Utterances finalize in background tasks, sent in order
  (hosted STT, `serialize=False`: transcribed in parallel so delays don't pile up).
  Hold + merge (`TURN_HOLD_MS`): reply LLM starts at once, but output waits if the text looks
  INCOMPLETE (punctuation first, LLM detector only if unclear); speech before it's shown (even
  if still transcribing) pauses it; the continuation replaces it (memory keeps part 1) and is
  transcribed with part 1 as STT context. LLM latency: `OPENROUTER_REASONING_EFFORT` (default none), `OPENROUTER_PROVIDER_SORT`.
- **TTS**: Kokoro (cheap, local). Needs `espeak-ng` installed on the system.
- **RAG**: agent tool `search_documents` (`app/services/tools/retriever.py`): Gemini embedding (768 dims) →
  Qdrant (`QDRANT_HOST` = full URL, `QDRANT_COLLECTION`, named vector `QDRANT_VECTOR_NAME`). Cancelled
  searches leave unanswered tool calls in memory; `drop_unanswered_tool_calls` middleware hides them from the LLM.
- **Frontend (`frontend/`, planned)**: Rive `.riv` avatar (`@rive-app/canvas`) + `wawa-lipsync` (npm).
  Lip sync runs in the browser on the audio actually being played → visemes drive Rive state machine inputs;
  emotion tag drives an emotion input. JS deps go in `frontend/package.json`, never `pyproject.toml`.

## Languages
MVP: English only. Full product must support 14: en, ru, es, de, fr, it, br (Portuguese–Brazil), tr, cs, fi,
sv, no, ko, hi. Keep this in mind when choosing STT/TTS models. Georgian (ka) is added as the team's
test language (low-resource: a good stress test). Parakeet, Vosk and Kokoro are not multilingual enough.

## Principles
- Streaming end-to-end; minimize time-to-first-audio.
- Sync is derived from played audio, not from server timing guesses.
- MVP scope: prefer simple and working over abstract and extensible.

## Dev
- Python 3.11–3.12 (Kokoro/torch constraint). Deps in `pyproject.toml`; install with `uv sync`.
- Secrets in `.env` (gitignored). Don't read or print it.
- Lint: `ruff check . && ruff format .` · Tests: `pytest` (`tests/conftest.py` blocks the real `.env`)
- Config: nested settings in `app/config.py`; `.env` names are `<GROUP>_<FIELD>` (e.g. `STT_PROVIDER`).
- Logs: `app/logs.py`, one line per event (`log_event`: stage, connection id, note). Wrap conversation text in
  `quote()` so `LOG_TEXT=false` (for real users) hides it. `LOG_LEVEL=DEBUG`: STT / turn-check details.

## Current status
- [x] .gitignore, pyproject.toml
- [x] Backend WebSocket skeleton (`/talk`)
- [x] Switchable STT (faster-whisper, vosk) wired into `/talk`
- [x] LLM agent streaming reply + emotion over `/talk`
- [ ] Sentence splitter → TTS (switchable, like STT) → binary audio
- [ ] Frontend Rive + wawa-lipsync
- [ ] Emotion output → Rive inputs

## Commits
After changing the project, end the final message with one suggested commit message covering all changes
together: Conventional Commits style (`feat:`, `fix:`, `chore:`, `docs:`, `refactor:`, `test:`, `build:`),
medium-sized: a clear subject line (≤ 72 chars) plus 2–5 short bullets for the main changes. No more.

## Maintaining this file
Update CLAUDE.md when a **durable** fact changes: architecture, a stack choice, a key decision and its reason,
a new command, or a status item. Keep it short (aim < 80 lines):
- Edit or replace existing lines rather than appending; delete what's no longer true.
- One line per fact. No code dumps, changelogs, or per-session notes. Git history covers those.
- Don't duplicate what's obvious from the code or `pyproject.toml`.
