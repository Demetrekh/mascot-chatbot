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
    {"type": "reply_cancel"}                      reply was cancelled (interrupt or new utterance);
                                                  discard the in-progress reply text.
    binary                                        TTS audio chunk (planned)
    {"type": "turn_end"}                          reply finished (not sent after an interrupt)
    {"type": "error", "message": str}
Audio arriving without speech_start implicitly starts an utterance. A new speech_end while a
reply is still running replaces that reply.

Continuation: if the user starts speaking again before the mascot has said anything (a pause
mid-sentence ended the utterance), the pending reply's audio is held. A misfire (speech_cancel)
releases it; otherwise, at speech_end, both utterances are merged into one LLM message and the
held reply (and what it added to memory) is dropped. The transcript message stays per utterance.
"""

import asyncio
import json
import logging
import re
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import suppress
from typing import Annotated, Any

from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect

from app.config import settings
from app.services.audio import warm_up_noise_reduction
from app.services.llm import (
    Emotion,
    forget_since,
    get_agent,
    memory_ids,
    split_emotion,
    stream_reply,
    warm_up,
)
from app.services.stt import STT, STTSession, get_stt
from app.services.tts import TTS, get_tts
from app.services.tts.splitter import has_words, split_sentences

logger = logging.getLogger(__name__)
timing_logger = logging.getLogger("app.timing")

_TTS_BYTES_PER_MS = 48  # PCM16 mono at 24 kHz
_SLOW_FEED_MS = 100  # log STT feed() calls that block the receive loop longer than this


async def _warm_up(stt: STT, agent: Any) -> None:
    """A client connected: open the STT, TTS and LLM connections before its first turn, so the
    first turn is not slower than the rest. Failures only cost that speed-up."""
    steps = {
        "STT": stt.warm_up(),
        "TTS": get_tts().warm_up(),
        "LLM": warm_up(agent),
        "NR": asyncio.to_thread(warm_up_noise_reduction),
    }
    results = await asyncio.gather(*steps.values(), return_exceptions=True)
    for name, result in zip(steps, results, strict=True):
        if isinstance(result, Exception):
            logger.warning("warm-up: %s failed: %r", name, result)


class _TurnTimer:
    """Stage timings of one turn, relative to the server receiving speech_end.
    Diagnostics only: each label is logged once."""

    def __init__(self, turn: int) -> None:
        self.turn = turn
        self.t0 = time.perf_counter()
        self._seen: set[str] = set()

    def mark(self, label: str, detail: str = "") -> None:
        if label in self._seen:
            return
        self._seen.add(label)
        elapsed = (time.perf_counter() - self.t0) * 1000
        timing_logger.info("turn %d  +%6.0f ms  %-26s %s", self.turn, elapsed, label, detail)


async def _mark_first(stream: AsyncIterator[str], timer: _TurnTimer, label: str):
    """Pass *stream* through, marking *label* when its first item arrives."""
    async for item in stream:
        timer.mark(label)
        yield item


async def _timed_tts(tts: TTS, sentence: str, idx: int, timer: _TurnTimer, tag: str):
    """tts.synthesize_stream with timings. first byte ~= done means the provider does not
    really stream; took > audio means generation is slower than playback (gaps)."""
    t_req = time.perf_counter()
    timer.mark(f"{tag}:tts[{idx}] request", repr(sentence[:50]))
    n_bytes = 0
    async for chunk in tts.synthesize_stream(sentence):
        if n_bytes == 0:
            ttfb = (time.perf_counter() - t_req) * 1000
            timer.mark(f"{tag}:tts[{idx}] first byte", f"(ttfb {ttfb:.0f} ms)")
        n_bytes += len(chunk)
        yield chunk
    took = (time.perf_counter() - t_req) * 1000
    audio = n_bytes / _TTS_BYTES_PER_MS
    timer.mark(f"{tag}:tts[{idx}] done", f"(took {took:.0f} ms, audio {audio:.0f} ms)")


_PUNCT = re.compile(r"[^\w\s]")


def _join(a: str, b: str) -> str:
    """Join two utterances' transcripts (a continuation) into one message."""
    return f"{a.strip()} {b.strip()}".strip()


def _same_words(a: str, b: str) -> bool:
    """True when *a* and *b* have the same words, ignoring case and punctuation. (A prefix is not
    enough: a reply to "what's the weather" is wrong for "what's the weather in Paris".)"""
    return _PUNCT.sub("", a).lower().split() == _PUNCT.sub("", b).lower().split()


router = APIRouter(tags=["talk"])


async def _text_tokens(stream, ws, timer: _TurnTimer, tag: str):
    """Get only tokens from LLM reply, ignore the emotion tags"""
    async for item in stream:
        if isinstance(item, Emotion):
            timer.mark(f"{tag}:emotion", item.value)
            await ws.send_json({"type": "emotion", "value": item.value})
        else:
            yield item


async def _reply(
    ws: WebSocket,
    agent: Any,
    text: str,
    thread_id: str,
    timer: _TurnTimer | None = None,
    tag: str = "reply",
    gate: asyncio.Event | None = None,
    spoke: asyncio.Event | None = None,
) -> None:
    """Stream one reply to the client. Cancelled on interrupt.
    Its first audio waits while *gate* is cleared (the user may be continuing their sentence);
    *spoke* is set when the first audio is sent.
    *timer*/*tag* only label the timing logs (tag: "spec" = speculative, "final")."""
    tts = get_tts()
    timer = timer or _TurnTimer(0)
    timer.mark(f"{tag}:start", repr(text[:50]))
    try:
        parts: list[str] = []
        # TTS runs in parallel: each chunk's request starts as soon as the LLM has produced the
        # chunk (at most tts.max_parallel at once), instead of waiting for the previous chunk's
        # audio. Each chunk gets its own audio queue; `streams` holds them in reply order, so
        # audio is still sent in order. Per-request TTS latency (~2 s) is then paid once per
        # reply instead of once per chunk.
        streams: asyncio.Queue[asyncio.Queue[bytes | None] | None] = asyncio.Queue()
        tts_slots = asyncio.Semaphore(tts.max_parallel)

        async with asyncio.TaskGroup() as tg:

            async def synthesize(sentence: str, idx: int, out: asyncio.Queue[bytes | None]):
                """Fill *out* with one chunk's audio, then None. A failed chunk is logged and
                skipped (its text was already sent) rather than failing the whole reply."""
                try:
                    async with tts_slots:
                        async for audio in _timed_tts(tts, sentence, idx, timer, tag):
                            out.put_nowait(audio)
                except Exception:
                    logger.exception("TTS failed for chunk %d, skipping its audio", idx)
                finally:
                    out.put_nowait(None)

            async def collect():
                llm = _mark_first(
                    stream_reply(agent, text, thread_id), timer, f"{tag}:llm first token"
                )
                tokens = _text_tokens(split_emotion(llm), ws, timer, tag)
                chunks = split_sentences(
                    tokens, whole_sentences=tts.whole_sentences, short_first=tts.short_first
                )
                async for sentence in chunks:
                    idx = len(parts)
                    timer.mark(f"{tag}:chunk[{idx}] ready", repr(sentence[:50]))
                    parts.append(sentence)
                    if has_words(sentence):  # a lone "!" at the end would be a silent request
                        out: asyncio.Queue[bytes | None] = asyncio.Queue()
                        tg.create_task(synthesize(sentence, idx, out))
                        streams.put_nowait(out)
                    await ws.send_json({"type": "reply", "text": sentence, "final": False})
                streams.put_nowait(None)

            async def send_audio():
                while (out := await streams.get()) is not None:
                    while (audio := await out.get()) is not None:
                        if spoke is None or not spoke.is_set():
                            while gate is not None and not gate.is_set():
                                timer.mark(f"{tag}:audio held", "(user is speaking again)")
                                await gate.wait()
                            if spoke is not None:
                                spoke.set()
                        timer.mark(f"{tag}:first audio sent")
                        await ws.send_bytes(audio)

            tg.create_task(collect())
            tg.create_task(send_audio())

        timer.mark(f"{tag}:done", f"({len(parts)} chunks)")
        await ws.send_json({"type": "reply", "text": "".join(parts), "final": True})
        await ws.send_json({"type": "turn_end"})
    except asyncio.CancelledError:
        timer.mark(f"{tag}:cancelled")
        with suppress(Exception):
            await ws.send_json({"type": "reply_cancel"})
        raise
    except Exception:
        logger.exception("reply failed")
        with suppress(Exception):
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
    reply_task: asyncio.Task | None = None
    reply_turn = 0  # utterance the current reply answers
    reply_memory: set[str] | None = None  # LLM memory (message ids) before the current reply
    reply_lock = asyncio.Lock()  # replace_reply calls run one at a time
    reply_text = ""  # text the current reply answers
    reply_spoke = asyncio.Event()  # the current reply has sent audio
    speak_gate = asyncio.Event()  # cleared: replies hold their first audio (user speaking again)
    speak_gate.set()
    continuing = False  # the user started speaking before the last utterance was answered
    last_finish: asyncio.Task[str] | None = None  # finish_turn of the last utterance
    turn = 0  # utterances ended so far
    audio_bytes = 0  # PCM16 16 kHz received in the current utterance (timing logs only)

    def cancel_reply() -> None:
        """Stop the current reply; what it added to memory stays (interrupt, disconnect)."""
        nonlocal reply_task
        if reply_task is not None and not reply_task.done():
            reply_task.cancel()
        reply_task = None

    async def replace_reply(
        text: str | None, this_turn: int, timer: _TurnTimer, tag: str, *, forget: bool
    ) -> None:
        """Cancel the current reply, then start one on *text* (None: just cancel).
        forget=True: the cancelled reply answered a misheard version of the same utterance, so
        if it was still running, remove what it added to memory (its user message and partial
        answer). Otherwise the model would later see two user messages for one utterance."""
        nonlocal reply_task, reply_turn, reply_memory, reply_text, reply_spoke
        async with reply_lock:
            old, before = reply_task, reply_memory
            reply_task = reply_memory = None
            if old is not None and not old.done():
                old.cancel()
                await asyncio.wait([old])  # memory must be settled before rollback/next reply
                if forget:
                    await forget_since(agent, thread_id, before)
            if text:
                reply_memory = await memory_ids(agent, thread_id)
                reply_turn, reply_text, reply_spoke = this_turn, text, asyncio.Event()
                reply_task = asyncio.create_task(
                    _reply(ws, agent, text, thread_id, timer, tag, speak_gate, reply_spoke)
                )

    def answer_pending() -> bool:
        """The last utterance has not been answered aloud yet: still being transcribed, or its
        reply has not sent audio."""
        if turn == 0 or (reply_turn == turn and reply_spoke.is_set()):
            return False
        if last_finish is not None and not last_finish.done():
            return True
        return reply_task is not None and not reply_task.done() and reply_turn == turn

    def known_text(task: asyncio.Task[str] | None, this_turn: int) -> str:
        """Best transcript of utterance *this_turn* so far: its final, else its reply's text."""
        if task is not None and task.done() and not task.cancelled() and not task.exception():
            return task.result()
        return reply_text if reply_turn == this_turn else ""

    turn_tasks: set[asyncio.Task] = set()  # cancelled on disconnect
    warm_task = asyncio.create_task(_warm_up(stt, agent))
    turn_tasks.add(warm_task)
    warm_task.add_done_callback(turn_tasks.discard)

    async def finish_turn(
        sess: STTSession,
        spec: str,
        timer: _TurnTimer,
        this_turn: int,
        prev: asyncio.Task[str] | None = None,
        prev_hint: str = "",
    ) -> str:
        """Final transcript -> keep the speculative reply or (re)start one. Runs as its own task
        so a slow STT call never blocks the receive loop (audio, interrupt, next utterance).
        *prev*: the previous utterance's finish_turn, when this utterance continues it (its
        text, else *prev_hint*, is prepended). Returns the text the reply answers."""
        timeout = settings.stt.finish_timeout_s
        try:
            final_text = await asyncio.wait_for(sess.finish(), timeout)
        except Exception as exc:  # TimeoutError included
            sess.cancel()
            if isinstance(exc, TimeoutError):
                logger.warning(
                    "turn %d: final transcript timed out after %.1f s", this_turn, timeout
                )
            else:
                logger.exception("turn %d: final transcription failed", this_turn)
            final_text = spec  # fall back to the speculative reply, if there is one
            if not final_text and this_turn == turn:
                await ws.send_json({"type": "error", "message": "speech recognition failed"})
        timer.mark("stt final", f"({type(stt).__name__}) {final_text[:50]!r}")
        await ws.send_json({"type": "transcript", "text": final_text, "final": True})
        if prev is not None:
            try:
                before = await prev
            except Exception:
                logger.warning(
                    "turn %d: previous utterance's transcript failed", this_turn, exc_info=True
                )
                before = prev_hint
            final_text = _join(before, final_text)
            logger.info("turn %d: continues turn %d -> %r", this_turn, this_turn - 1, final_text)
        if this_turn != turn:
            logger.info("turn %d: a newer utterance ended meanwhile, leaving its reply", this_turn)
            return final_text
        # The current reply is this utterance's speculative one (if any): drop its memory on replace.
        same_utterance = reply_turn == this_turn
        if not final_text:
            await replace_reply(None, this_turn, timer, "final", forget=same_utterance)
            await ws.send_json({"type": "turn_end"})
            return final_text
        if spec and _same_words(spec, final_text):
            logger.info("turn %d: final matches partial, keeping speculative reply", this_turn)
            return final_text
        logger.info(
            "turn %d: starting reply on final transcript (spec=%r final=%r)",
            this_turn,
            spec[:60],
            final_text[:60],
        )
        await replace_reply(final_text, this_turn, timer, "final", forget=same_utterance)
        return final_text

    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break

            if (chunk := msg.get("bytes")) is not None:
                if session is None:
                    session, last_partial, audio_bytes = stt.create_session(), "", 0
                audio_bytes += len(chunk)
                t_feed = time.perf_counter()
                partial = await session.feed(chunk)
                feed_ms = (time.perf_counter() - t_feed) * 1000
                if feed_ms > _SLOW_FEED_MS:
                    timing_logger.info("stt feed() blocked the receive loop %.0f ms", feed_ms)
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
                    if session is not None:
                        session.cancel()
                    session, last_partial, audio_bytes = stt.create_session(), "", 0
                    if not continuing and answer_pending():
                        # Maybe a pause mid-sentence ended the last utterance: don't let its
                        # reply talk over the user. Released on misfire, merged at speech_end.
                        continuing = True
                        speak_gate.clear()
                        logger.info(
                            "turn %d: user speaks again before the answer, holding it", turn
                        )
                case "speech_end":
                    if session is None:
                        continue
                    turn += 1
                    timer = _TurnTimer(turn)
                    timer.mark(
                        "speech_end received",
                        f"(utterance audio {audio_bytes / 32:.0f} ms, "
                        f"partial={bool(last_partial.strip())})",
                    )
                    # Speculative execution: start LLM on the last partial while
                    # the final STT transcription runs in parallel.
                    speculative_text = last_partial.strip()
                    logger.info(
                        "speech_end: last_partial=%r speculative=%s",
                        speculative_text[:80] if speculative_text else "",
                        bool(speculative_text),
                    )
                    prev, prev_hint = None, ""
                    if continuing:
                        # One message for both utterances; the held reply to the first part
                        # and what it added to memory are dropped.
                        continuing = False
                        prev, prev_hint = last_finish, known_text(last_finish, turn - 1)
                        if speculative_text:
                            speculative_text = _join(prev_hint, speculative_text)
                        await replace_reply(
                            speculative_text or None,
                            turn,
                            timer,
                            "spec",
                            forget=reply_turn == turn - 1,
                        )
                        speak_gate.set()
                    elif speculative_text:
                        # Replaces a reply to an *earlier* utterance: its memory stays.
                        await replace_reply(speculative_text, turn, timer, "spec", forget=False)
                    task = asyncio.create_task(
                        finish_turn(session, speculative_text, timer, turn, prev, prev_hint)
                    )
                    last_finish = task
                    turn_tasks.add(task)
                    task.add_done_callback(turn_tasks.discard)
                    session = None
                case "speech_cancel":
                    if session is not None:
                        session.cancel()
                    session, last_partial, audio_bytes = None, "", 0
                    if continuing:  # only noise: let the held answer play
                        continuing = False
                        speak_gate.set()
                case "interrupt":
                    cancel_reply()
                case other:
                    await ws.send_json({"type": "error", "message": f"unknown type: {other!r}"})
    except WebSocketDisconnect:
        pass
    finally:
        for task in turn_tasks:
            task.cancel()
        if session is not None:
            session.cancel()
        cancel_reply()
