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
    {"type": "transcript_corrected", "text": str} 0..1 per reply, before emotion: the LLM's reading
                                                  of the final transcript with misheard words
                                                  fixed. Replaces the final transcript on screen.
    {"type": "emotion", "value": str}             once per reply, before any reply text/audio
    {"type": "reply", "text": str, "final": bool}
        final=false: next piece of the reply (append);  final=true: the full reply text.
    binary                                        TTS audio chunk (planned)
    {"type": "turn_end"}                          reply finished (not sent after an interrupt)
    {"type": "error", "message": str}
Final transcripts that are noise/hallucinations ("Thank you.") are sent as text="" with no reply
(STT_DROP_HALLUCINATIONS). Audio arriving without speech_start implicitly starts an utterance
(also audio that keeps coming after turn_detected). A new final transcript while a reply is
still running replaces that reply. Utterances are transcribed in the background (audio keeps
flowing); their transcripts and replies still go out in utterance order.
"""

import asyncio
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import suppress
from typing import Annotated, Any

from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect

from app.config import STT_SAMPLE_RATE, settings
from app.services.llm import Emotion, Heard, get_agent, split_emotion, split_heard, stream_reply
from app.services.stt import STT, BatchSTT, STTSession, get_stt
from app.services.stt.filters import is_noise_transcript
from app.services.turn import TurnDetector, TurnTracker, get_turn_detector

logger = logging.getLogger(__name__)

router = APIRouter(tags=["talk"])


async def _reply(ws: WebSocket, agent: Any, text: str, thread_id: str) -> None:
    """Stream one reply to the client. Cancelled on interrupt."""

    async def without_heard() -> AsyncIterator[str]:
        """Send the LLM's corrected transcript (if it changed anything), pass on the rest."""
        async for item in split_heard(stream_reply(agent, text, thread_id)):
            if not isinstance(item, Heard):
                yield item
            elif item and item != text.strip():
                await ws.send_json({"type": "transcript_corrected", "text": str(item)})

    try:
        parts: list[str] = []
        async for item in split_emotion(without_heard()):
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


# On speech_end, a turn-check transcription missing at most this much audio at the end is reused
# instead of decoding again. ~ the VAD's trailing silence (REDEMPTION_MS 300) plus margin.
REUSE_MAX_MISSING_MS = 400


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
    audio_bytes = 0  # received in the current utterance
    reply_task: asyncio.Task | None = None
    # Utterances being finalized (transcribe -> transcript -> reply), in order. Run as tasks so
    # the receive loop keeps reading audio while Whisper works.
    final_tasks: set[asyncio.Task] = set()
    last_final: asyncio.Task | None = None
    window_bytes = settings.turn.window_ms * STT_SAMPLE_RATE * 2 // 1000
    reuse_tolerance = REUSE_MAX_MISSING_MS * STT_SAMPLE_RATE * 2 // 1000

    def cancel_reply() -> None:
        nonlocal reply_task
        if reply_task is not None and not reply_task.done():
            reply_task.cancel()
        reply_task = None

    async def finish_turn(text: str) -> None:
        """Final transcript -> client, then start the reply."""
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

    def end_utterance(get_text: Callable[[], Awaitable[str]]) -> None:
        """Finalize an utterance in the background; results go out in utterance order."""
        nonlocal last_final

        async def finalize(previous: asyncio.Task | None) -> None:
            try:
                text = await get_text()
                if previous is not None:
                    await asyncio.wait([previous])  # earlier utterance's transcript goes first
                await finish_turn(text)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("finalizing utterance failed")
                with suppress(Exception):
                    await ws.send_json({"type": "error", "message": "transcription failed"})
                    await ws.send_json({"type": "turn_end"})

        last_final = asyncio.create_task(finalize(last_final))
        final_tasks.add(last_final)
        last_final.add_done_callback(final_tasks.discard)

    async def final_text(ending: STTSession, ending_tracker: TurnTracker | None, size: int) -> str:
        started = time.perf_counter()
        text, source = None, type(stt).__name__
        if ending_tracker is not None:
            try:
                if isinstance(stt, BatchSTT):  # streaming finish() is cheap: no reuse needed
                    text = await ending_tracker.text_covering(size - reuse_tolerance)
                    source = "reused turn check"
            finally:
                ending_tracker.close()  # queued turn checks are skipped, not decoded
        if text is None:
            source = type(stt).__name__
            text = await ending.finish()
        logger.info(
            "STT %s: %.2f s for %.1f s of audio",
            source,
            time.perf_counter() - started,
            size / (STT_SAMPLE_RATE * 2),
        )
        return text

    async def transcribe_so_far(pcm: bytes, wanted: Callable[[], bool]) -> str | None:
        """Text for everything heard so far in this utterance (for the turn detector)."""
        if isinstance(stt, BatchSTT):
            return await asyncio.to_thread(stt.run, pcm, fast=True, wanted=wanted)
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

            async def detected_text() -> str:
                return text

            end_utterance(detected_text)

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
                    ending, ending_tracker, size = session, tracker, audio_bytes
                    session, tracker = None, None
                    logger.info("speech_end received (%.1f s of audio)", size / 32_000)
                    end_utterance(lambda e=ending, t=ending_tracker, s=size: final_text(e, t, s))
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
        for task in list(final_tasks):
            task.cancel()
        cancel_reply()
