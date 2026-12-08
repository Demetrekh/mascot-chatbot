"""/talk WebSocket: bidirectional voice channel between browser and backend.

Protocol
  client -> server
    {"type": "speech_start"}    VAD detected speech; starts a new utterance
    binary                      audio chunks while speaking (PCM16, 16 kHz, mono)
    {"type": "speech_end"}      VAD detected end of speech; triggers the reply
    {"type": "speech_cancel"}   VAD misfire; drop the current utterance, no reply
    {"type": "interrupt"}       user barged in; cancel the current reply
  server -> client
    {"type": "transcript", "text": str, "final": bool}
        final=false: partial, 0..n per utterance (streaming STT, or STT_PARTIALS=true for batch);
                     may change between updates, so clients replace rather than append.
        final=true:  exactly once per utterance, after speech_end or turn_detected.
    {"type": "turn_detected"}                     TURN_DETECTOR decided the sentence is complete
                                                  before speech_end; the reply starts now.
                                                  Clients may end their utterance here.
    {"type": "emotion", "value": str}             once per reply, before any reply text/audio
    {"type": "reply", "text": str, "final": bool}
        final=false: next piece of the reply (append);  final=true: the full reply text.
    binary                                        TTS audio chunk (planned)
    {"type": "turn_end"}                          reply finished (not sent after an interrupt)
    {"type": "error", "message": str}
Final transcripts that are noise/hallucinations ("Thank you.") are sent as text="" with no reply
(STT_DROP_HALLUCINATIONS). Audio arriving without speech_start implicitly starts an utterance
(also audio that keeps coming after turn_detected). A new final transcript while a reply is
still running replaces that reply.
"""

import asyncio
import json
import logging
import time
import uuid
from contextlib import suppress
from typing import Annotated, Any

from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect

from app.config import STT_SAMPLE_RATE, settings
from app.services.llm import Emotion, get_agent, split_emotion, stream_reply
from app.services.stt import STT, BatchSTT, STTSession, get_stt
from app.services.stt.filters import is_noise_transcript
from app.services.turn import TurnDetector, TurnTracker, get_turn_detector

logger = logging.getLogger(__name__)

router = APIRouter(tags=["talk"])


async def _reply(ws: WebSocket, agent: Any, text: str, thread_id: str) -> None:
    """Stream one reply to the client. Cancelled on interrupt."""
    try:
        parts: list[str] = []
        async for item in split_emotion(stream_reply(agent, text, thread_id)):
            if isinstance(item, Emotion):
                await ws.send_json({"type": "emotion", "value": item.value})
            else:
                parts.append(item)
                await ws.send_json({"type": "reply", "text": item, "final": False})
                # TODO: sentence splitter -> TTS -> binary audio
        await ws.send_json({"type": "reply", "text": "".join(parts), "final": True})
        await ws.send_json({"type": "turn_end"})
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.exception("reply failed")
        with suppress(Exception):  # the socket may already be closed
            await ws.send_json({"type": "error", "message": "reply failed"})
            await ws.send_json({"type": "turn_end"})


@router.websocket("/talk")
async def talk(
    ws: WebSocket,
    stt: Annotated[STT, Depends(get_stt)],
    agent: Annotated[Any, Depends(get_agent)],
    detector: Annotated[TurnDetector | None, Depends(get_turn_detector)],
) -> None:
    await ws.accept()
    thread_id = uuid.uuid4().hex  # conversation memory is per connection
    session: STTSession | None = None
    tracker: TurnTracker | None = None
    last_partial = ""
    audio_bytes = 0  # received in the current utterance (for the STT timing log)
    reply_task: asyncio.Task | None = None
    window_bytes = settings.turn.window_ms * STT_SAMPLE_RATE * 2 // 1000

    def cancel_reply() -> None:
        nonlocal reply_task
        if reply_task is not None and not reply_task.done():
            reply_task.cancel()
        reply_task = None

    async def finish_turn(text: str) -> None:
        """Final transcript -> client, then start the reply (shared by speech_end and detector)."""
        nonlocal reply_task
        if text and settings.stt.drop_hallucinations and is_noise_transcript(text):
            logger.info("dropped noise transcript: %r", text)
            text = ""  # client clears its live line; no LLM call
        await ws.send_json({"type": "transcript", "text": text, "final": True})
        if not text:
            await ws.send_json({"type": "turn_end"})
            return
        cancel_reply()
        reply_task = asyncio.create_task(_reply(ws, agent, text, thread_id))

    async def transcribe_so_far(pcm: bytes) -> str:
        """Text for everything heard so far in this utterance (for the turn detector)."""
        if isinstance(stt, BatchSTT):
            return await asyncio.to_thread(stt.transcribe, pcm, fast=True)
        return last_partial  # streaming STT already keeps a running partial

    def start_utterance() -> None:
        nonlocal session, tracker, last_partial, audio_bytes
        close_tracker()
        session, last_partial, audio_bytes = stt.create_session(), "", 0
        if detector is None:
            return
        this_session = session
        started = time.perf_counter()

        async def on_complete(text: str) -> None:
            nonlocal session, tracker
            if session is not this_session:  # utterance already ended via speech_end/cancel
                return
            session, tracker = None, None
            logger.info(
                "turn detected after %.1f s of speech: %r", time.perf_counter() - started, text
            )
            await ws.send_json({"type": "turn_detected"})
            await finish_turn(text)

        tracker = TurnTracker(transcribe_so_far, detector, window_bytes, on_complete)

    def close_tracker() -> None:
        nonlocal tracker
        if tracker is not None:
            tracker.close()
            tracker = None

    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break

            if (chunk := msg.get("bytes")) is not None:
                if session is None:
                    start_utterance()
                audio_bytes += len(chunk)
                if tracker is not None:
                    tracker.add(chunk)
                partial = await session.feed(chunk)
                if partial and partial != last_partial:
                    last_partial = partial
                    await ws.send_json({"type": "transcript", "text": partial, "final": False})
                continue

            try:
                event = json.loads(msg.get("text") or "")
            except json.JSONDecodeError:
                event = None
            if not isinstance(event, dict):
                await ws.send_json({"type": "error", "message": "expected a JSON object"})
                continue

            match event.get("type"):
                case "speech_start":
                    # Don't cancel the reply here: speech_start may still turn out to be a
                    # misfire. Barge-in comes as "interrupt" once speech is confirmed.
                    start_utterance()
                case "speech_end":
                    if session is None:  # nothing heard, or the detector already ended it
                        continue
                    ending, session = session, None
                    close_tracker()
                    logger.info("speech_end received (%.1f s of audio)", audio_bytes / 32_000)
                    started = time.perf_counter()
                    text = await ending.finish()
                    logger.info(
                        "STT %s: %.2f s for %.1f s of audio",
                        type(stt).__name__,
                        time.perf_counter() - started,
                        audio_bytes / (STT_SAMPLE_RATE * 2),
                    )
                    await finish_turn(text)
                case "speech_cancel":
                    close_tracker()
                    session, last_partial = None, ""
                case "interrupt":
                    cancel_reply()
                case other:
                    await ws.send_json({"type": "error", "message": f"unknown type: {other!r}"})
    except WebSocketDisconnect:
        pass
    finally:
        close_tracker()
        cancel_reply()
