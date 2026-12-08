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
        final=true:  exactly once per utterance, after speech_end.
    {"type": "emotion", "value": str}             once per reply, before any reply text/audio
    {"type": "reply", "text": str, "final": bool}
        final=false: next piece of the reply (append);  final=true: the full reply text.
    binary                                        TTS audio chunk (planned)
    {"type": "turn_end"}                          reply finished (not sent after an interrupt)
    {"type": "error", "message": str}
Final transcripts that are noise/hallucinations ("Thank you.") are sent as text="" with no reply
(STT_DROP_HALLUCINATIONS). Audio arriving without speech_start implicitly starts an utterance. A new speech_end while a
reply is still running replaces that reply.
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
from app.services.stt import STT, STTSession, get_stt
from app.services.stt.filters import is_noise_transcript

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
) -> None:
    await ws.accept()
    thread_id = uuid.uuid4().hex  # conversation memory is per connection
    session: STTSession | None = None
    last_partial = ""
    audio_bytes = 0  # received in the current utterance (for the STT timing log)
    reply_task: asyncio.Task | None = None

    def cancel_reply() -> None:
        nonlocal reply_task
        if reply_task is not None and not reply_task.done():
            reply_task.cancel()
        reply_task = None

    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break

            if (chunk := msg.get("bytes")) is not None:
                if session is None:
                    session, last_partial, audio_bytes = stt.create_session(), "", 0
                audio_bytes += len(chunk)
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
                    session, last_partial, audio_bytes = stt.create_session(), "", 0
                case "speech_end":
                    if session is None:
                        continue
                    started = time.perf_counter()
                    text = await session.finish()
                    session = None
                    logger.info(
                        "STT %s: %.2f s for %.1f s of audio",
                        type(stt).__name__,
                        time.perf_counter() - started,
                        audio_bytes / (STT_SAMPLE_RATE * 2),
                    )
                    if text and settings.stt.drop_hallucinations and is_noise_transcript(text):
                        logger.info("dropped noise transcript: %r", text)
                        text = ""  # client clears its live line; no LLM call
                    await ws.send_json({"type": "transcript", "text": text, "final": True})
                    if not text:
                        await ws.send_json({"type": "turn_end"})
                        continue
                    cancel_reply()
                    reply_task = asyncio.create_task(_reply(ws, agent, text, thread_id))
                case "speech_cancel":
                    session, last_partial = None, ""
                case "interrupt":
                    cancel_reply()
                case other:
                    await ws.send_json({"type": "error", "message": f"unknown type: {other!r}"})
    except WebSocketDisconnect:
        pass
    finally:
        cancel_reply()
