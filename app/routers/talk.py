"""/talk WebSocket: bidirectional voice channel between browser and backend.

Protocol
  client -> server
    {"type": "speech_start"}    VAD detected speech; starts a new utterance
    binary                      audio chunks while speaking (PCM16, 16 kHz, mono)
    {"type": "speech_end"}      VAD detected end of speech; triggers the reply
    {"type": "speech_cancel"}   VAD misfire; drop the current utterance, no reply
    {"type": "interrupt"}       user barged in; cancel the current reply
    {"type": "set_language", "language": str}
                                language for this connection: a code (en, ka, ...) or "auto"
                                (STT detects it, the bot replies in it). Default: STT_LANGUAGE.
                                Applies from the next utterance; the conversation memory stays.
    {"type": "reset_speaker"}   SPEAKER_LOCK: forget the user's voice; the next speaker enrolls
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
    {"type": "speaker", "event": str, "score": float | null}
        SPEAKER_LOCK: "enrolled" (this voice is now the user), "other" (another voice: the
        utterance is ignored, its final transcript is ""; also has "text": what was ignored),
        "reset", "disabled" (lock is off).
Final transcripts that are noise/hallucinations ("Thank you.") are sent as text="" with no reply
(STT_DROP_HALLUCINATIONS). Audio arriving without speech_start implicitly starts an utterance
(also audio that keeps coming after turn_detected). A new final transcript while a reply is
still running replaces that reply. Utterances are transcribed in the background (audio keeps
flowing); their transcripts and replies still go out in utterance order.

Hold + merge (TURN_HOLD_MS): the reply starts right after the final transcript, but if the
detector finds the sentence incomplete ("can you tell me"), its output is held back for up to
TURN_HOLD_MS. If the user starts speaking again before the reply is shown, it stays paused; the
next final transcript then replaces it, and the model answers both parts as one question
(speech_cancel or an empty transcript release the paused reply instead).
"""

import asyncio
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import aclosing, suppress
from dataclasses import dataclass, field
from typing import Annotated, Any

from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect

from app.config import STT_SAMPLE_RATE, settings
from app.logs import connection, log_event, quote
from app.services.llm import Emotion, Heard, get_agent, split_emotion, split_heard, stream_reply
from app.services.llm.agent import is_supported_language
from app.services.llm.emotion import strip_stray_tags
from app.services.speaker import Check, Encoder, SpeakerLock, Verdict, get_speaker_encoder
from app.services.stt import STT, BatchSTT, STTSession, get_stt
from app.services.stt.filters import is_noise_transcript
from app.services.stt.recordings import save_utterance
from app.services.turn import TurnDetector, TurnTracker, get_turn_detector, quick_completeness

logger = logging.getLogger(__name__)

router = APIRouter(tags=["talk"])


async def _reply(
    ws: WebSocket, agent: Any, text: str, thread_id: str, state: "_Reply", language: str = ""
) -> str:
    """Stream one reply to the client; return its full text ("" on failure). Cancelled on
    interrupt.

    The LLM starts at once, but nothing is sent while `state.release` is clear (hold, or the
    user speaking again before the first piece went out): the stream just pauses. Cancelling a reply that was never released leaves only the user's
    message in the conversation memory (the unseen answer is not saved), so a continuation
    is answered together with it.
    """

    async def send(msg: dict) -> None:
        if not state.release.is_set():
            await state.release.wait()
        state.sent = True  # set before the await: from here on the reply counts as shown
        await ws.send_json(msg)

    async def without_heard(raw: AsyncIterator[str]) -> AsyncIterator[str]:
        """Send the LLM's corrected transcript (if it changed anything), pass on the rest."""
        async for item in split_heard(raw):
            if not isinstance(item, Heard):
                yield item
            elif item and item != text.strip():
                await send({"type": "transcript_corrected", "text": str(item)})
                log_event(logger, "HEARD", quote(item), "corrected by the LLM")

    timing = state.timing
    emotion = ""
    try:
        parts: list[str] = []
        async with aclosing(stream_reply(agent, text, thread_id, language)) as raw:
            async for item in strip_stray_tags(split_emotion(without_heard(raw))):
                if isinstance(item, Emotion):
                    emotion = item.value
                    await send({"type": "emotion", "value": item.value})
                else:
                    parts.append(item)
                    await send({"type": "reply", "text": item, "final": False})
                    if timing.first_word_s is None:
                        timing.first_word_s = timing.since_speech()
                    # TODO: sentence splitter -> TTS -> binary audio
        full = "".join(parts)
        await send({"type": "reply", "text": full, "final": True})
        await ws.send_json({"type": "turn_end"})
        log_event(logger, "REPLY", quote(full), emotion)
        log_event(logger, "TURN", timing.summary(), "counted from the end of speech")
        return full
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.exception("reply failed")
        with suppress(Exception):  # the socket may already be closed
            await ws.send_json({"type": "error", "message": "reply failed"})
            await ws.send_json({"type": "turn_end"})
        return ""


BYTES_PER_S = STT_SAMPLE_RATE * 2  # PCM16 mono
# On speech_end, a turn-check transcription missing at most this much audio at the end is reused
# instead of decoding again. ~ the VAD's trailing silence (REDEMPTION_MS 300) plus margin.
REUSE_MAX_MISSING_MS = 400
# Max wait for the "is the sentence complete?" answer after speech_end; slower = treat as complete.
HOLD_DETECTOR_TIMEOUT_S = 1.0
# SPEAKER_LOCK: check the voice this far into an utterance, while it is still being spoken: if
# it is someone else, the turn detector stops transcribing it.
EARLY_SPEAKER_CHECK_MS = 1500
VOICE_LABELS = {  # for the logs
    Verdict.SHORT: "too short to judge, accepted",
    Verdict.WAITING: "too short to save the voice, accepted",
    Verdict.ENROLLED: "new voice",
    Verdict.MATCH: "user",
    Verdict.OTHER: "another voice, ignored",
}


def hold_seconds(text: str, hold_s: float, trailing_s: float) -> float:
    """How long to hold back the reply to an incomplete-looking sentence: longer if the speaker
    trailed off ("...", "…"), they are very likely to continue."""
    return max(hold_s, trailing_s) if text.rstrip().endswith(("...", "…")) else hold_s


@dataclass
class _Timing:
    """Where the time of one turn goes (logs only). Create it when the speech ends."""

    audio_s: float  # length of the utterance
    stt_s: float | None = None  # transcription alone; None: the text of a turn check was reused
    ended: float = field(default_factory=time.perf_counter)
    # Seconds since the speech ended:
    heard_s: float = 0.0  # final transcript ready
    first_word_s: float | None = None  # first piece of the reply sent

    def since_speech(self) -> float:
        return time.perf_counter() - self.ended

    def stt_note(self) -> str:
        stt = "from a turn check" if self.stt_s is None else f"STT {self.stt_s:.2f} s"
        return f"{self.audio_s:.1f} s audio · {stt}"

    def summary(self) -> str:
        first = "-" if self.first_word_s is None else f"{self.first_word_s:.2f}"
        return f"heard {self.heard_s:.2f} → first word {first} → done {self.since_speech():.2f} s"


class _Reply:
    """A running reply; its output is sent while `release` is set (at once, or after a hold).
    It counts as shown only once its first piece was actually sent (`sent`): the LLM may still
    be thinking when the user starts the next sentence."""

    def __init__(self, text: str, timing: _Timing) -> None:
        self.text = text
        self.timing = timing
        self.task: asyncio.Task | None = None
        self.release = asyncio.Event()
        self.sent = False
        self.hold: asyncio.Task | None = None  # decides when to release
        self.paused = False  # user spoke again before it was shown: maybe a continuation

    @property
    def shown(self) -> bool:
        return self.sent

    def pause(self) -> None:
        self.paused = True
        self.release.clear()  # released but nothing sent yet: close the gate again
        if self.hold is not None:
            self.hold.cancel()

    def resume(self) -> None:
        self.paused = False
        self.release.set()

    def cancel(self) -> None:
        if self.hold is not None:
            self.hold.cancel()
        if self.task is not None and not self.task.done():
            self.task.cancel()


@router.websocket("/talk")
async def talk(
    ws: WebSocket,
    stt: Annotated[STT, Depends(get_stt)],
    agent: Annotated[Any, Depends(get_agent)],
    detector: Annotated[TurnDetector | None, Depends(get_turn_detector)],
    encoder: Annotated[Encoder | None, Depends(get_speaker_encoder)],
) -> None:
    await ws.accept()
    # SPEAKER_LOCK: this connection's voice lock (voiceprint in memory only)
    speaker = SpeakerLock(encoder, settings.speaker) if encoder is not None else None
    keep_audio = settings.stt.save_audio or speaker is not None
    thread_id = uuid.uuid4().hex  # conversation memory is per connection
    language = settings.stt.language  # chosen by the client via set_language
    connection.set(thread_id[:4])  # shown on every log line of this connection
    connected_at = time.perf_counter()
    log_event(logger, "CONNECT", f"connected · language {language}")
    session: STTSession | None = None
    tracker: TurnTracker | None = None
    last_partial = ""
    audio_bytes = 0  # received in the current utterance
    recorded = bytearray()  # current utterance audio (STT_SAVE_AUDIO or SPEAKER_LOCK only)
    reply: _Reply | None = None
    last_reply = ""  # the bot's last shown reply: STT context for the next utterance
    hold_s = settings.turn.hold_ms / 1000
    # Utterances being finalized (transcribe -> transcript -> reply), in order. Run as tasks so
    # the receive loop keeps reading audio while Whisper works.
    final_tasks: set[asyncio.Task] = set()
    last_final: asyncio.Task | None = None
    ended = 0  # utterances ended so far (numbers them for the continuation check)
    window_bytes = settings.turn.window_ms * STT_SAMPLE_RATE * 2 // 1000
    reuse_tolerance = REUSE_MAX_MISSING_MS * STT_SAMPLE_RATE * 2 // 1000

    def cancel_reply() -> None:
        nonlocal reply
        if reply is not None:
            reply.cancel()
        reply = None

    async def hold_if_incomplete(held: _Reply) -> None:
        """Release at once if the sentence is complete; otherwise after TURN_HOLD_MS.
        Punctuation decides first (no LLM call); only unclear text goes to the detector."""
        quick = quick_completeness(held.text)
        try:
            if quick is not None:
                complete = quick
            else:
                complete = await asyncio.wait_for(
                    detector.is_complete(held.text), HOLD_DETECTOR_TIMEOUT_S
                )
        except asyncio.CancelledError:
            raise
        except TimeoutError:
            logger.warning(
                "hold check slower than %.1f s; releasing reply", HOLD_DETECTOR_TIMEOUT_S
            )
            complete = True
        except Exception:  # failing detector: don't hold the reply back
            logger.exception("hold check failed; releasing reply")
            complete = True
        if not complete:
            wait = hold_seconds(held.text, hold_s, settings.turn.trailing_hold_ms / 1000)
            log_event(
                logger,
                "PAUSE",
                f"sentence looks incomplete: waiting up to {wait:.1f} s for more",
            )
            await asyncio.sleep(wait)
        held.release.set()

    def stt_context() -> str:
        """Prompt for STT: the bot's last reply, plus the user's previous part if its reply
        isn't shown yet (held or paused: maybe unfinished, e.g. "what is the capital of")."""
        parts = [last_reply]
        if reply is not None and not reply.shown:
            parts.append(reply.text)
        return " ".join(part for part in parts if part)

    def remember_reply(task: asyncio.Task) -> None:
        nonlocal last_reply
        if not task.cancelled() and task.exception() is None and task.result():
            last_reply = task.result()

    def start_reply(text: str, timing: _Timing, later_pending: bool = False) -> None:
        nonlocal reply
        cancel_reply()
        reply = _Reply(text, timing)
        reply.task = asyncio.create_task(_reply(ws, agent, text, thread_id, reply, language))
        reply.task.add_done_callback(remember_reply)
        if session is not None or later_pending:
            # The user already spoke again (still speaking, or that part is still being
            # transcribed): maybe a continuation, so keep this reply unseen for now.
            reply.paused = True
        elif detector is not None and hold_s > 0:
            reply.hold = asyncio.create_task(hold_if_incomplete(reply))
        else:
            reply.release.set()

    async def finish_turn(text: str, timing: _Timing, later_pending: bool = False) -> None:
        """Final transcript -> client, then start the reply. `later_pending`: a later utterance
        has already ended and is still being transcribed."""
        if text and settings.stt.drop_hallucinations and is_noise_transcript(text):
            log_event(logger, "HEARD", f"ignored as noise: {quote(text)}", timing.stt_note())
            text = ""  # client clears its live line; no LLM call
        elif text:
            timing.heard_s = timing.since_speech()
            log_event(logger, "HEARD", quote(text), timing.stt_note())
        else:
            logger.debug("nothing to answer (no words, or another voice)")
        await ws.send_json({"type": "transcript", "text": text, "final": True})
        paused = reply if reply is not None and reply.paused else None
        if not text:
            if paused is not None:
                paused.resume()  # it was noise, not a continuation: show the held reply
            await ws.send_json({"type": "turn_end"})
            return
        if paused is not None:
            # Continuation of the unfinished sentence: drop the unseen reply; the memory keeps
            # the first part, so the model answers both parts as one question.
            log_event(logger, "PAUSE", f"answered together with {quote(paused.text)}")
        start_reply(text, timing, later_pending)

    async def voice_check(audio: bytes) -> Check | None:
        """SPEAKER_LOCK check in a worker thread; None if the model fails (then accept)."""
        try:
            return await asyncio.to_thread(speaker.check, audio)
        except Exception:  # broken model: don't lock the user out
            logger.exception("speaker check failed; utterance accepted")
            return None

    async def check_speaker(
        get_text: Callable[[], Awaitable[str]],
        audio: bytes,
        drop: Callable[[], None] | None = None,
    ) -> str:
        """Transcribe the utterance unless it's another voice (SPEAKER_LOCK) -> "" (dropped like
        noise: no reply). Other people's speech must not keep STT busy:
        - local STT (one decode at a time): check first (~0.1 s), transcribe only the user;
        - hosted STT (parallel): both at once; if the check says "other" first, don't wait.
        `drop`: cleanup when the utterance is dropped without transcribing (its turn tracker)."""
        if speaker is None or not audio:
            return await get_text()
        check = asyncio.create_task(voice_check(audio))
        transcribe: asyncio.Task[str] | None = None
        try:
            if not stt.serialize:
                transcribe = asyncio.create_task(get_text())
                await asyncio.wait({check, transcribe}, return_when=asyncio.FIRST_COMPLETED)
            result = await check
            accepted = result is None or result.accepted
            if not accepted and transcribe is not None and not transcribe.done():
                transcribe.cancel()  # someone else: the transcript isn't needed
            text = ""
            if transcribe is not None and not transcribe.cancelled():
                text = await transcribe if accepted or transcribe.done() else ""
            elif accepted:
                text = await get_text()
        except BaseException:
            for task in (check, transcribe):
                if task is not None:
                    task.cancel()
            raise
        if result is None:
            return text
        who = VOICE_LABELS[result.verdict]
        if result.score is not None:
            who += f" · score {result.score:.2f}"
        if not result.accepted and text:
            who += f" · {quote(text)}"  # to see whether it was the user (threshold too strict)
        note = f"{result.speech_ms / 1000:.1f} s speech · check {result.took_ms} ms"
        log_event(logger, "VOICE", who, note)
        if not result.accepted:
            if drop is not None:
                drop()
            # The text is sent along so you can see whether it was you (threshold too strict).
            event = {"type": "speaker", "event": "other", "score": result.score, "text": text}
            await ws.send_json(event)
            return ""
        # Only real speech teaches the voice: noise / hallucinations ("Thank you.") never do.
        noise = settings.stt.drop_hallucinations and is_noise_transcript(text)
        if text and not noise and speaker.learn(result):
            note = f"{result.speech_ms / 1000:.1f} s speech"
            log_event(logger, "VOICE", "saved as the user's voice", note)
            await ws.send_json({"type": "speaker", "event": "enrolled", "score": None})
        return text

    def end_utterance(
        get_text: Callable[[], Awaitable[str]],
        timing: _Timing,
        audio: bytes = b"",
        drop: Callable[[], None] | None = None,
    ) -> None:
        """Finalize an utterance in the background; results go out in utterance order.
        `audio`, `drop`: for the speaker check (SPEAKER_LOCK, see check_speaker)."""
        nonlocal last_final, ended
        ended += 1
        number = ended

        async def finalize(previous: asyncio.Task | None) -> None:
            try:
                if stt.serialize:
                    # Local model: earlier utterance first. Its text is then known when this one
                    # is transcribed (context), and the model decodes one at a time anyway.
                    if previous is not None:
                        await asyncio.wait([previous])
                    text = await check_speaker(get_text, audio, drop)
                else:
                    # Hosted: transcribe at once, in parallel with earlier utterances still in
                    # flight; otherwise slow transcriptions queue up and the delay keeps growing.
                    text = await check_speaker(get_text, audio, drop)
                    if previous is not None:
                        await asyncio.wait([previous])  # transcripts still go out in order
                await finish_turn(text, timing, later_pending=number != ended)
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

    async def final_text(
        ending: STTSession,
        ending_tracker: TurnTracker | None,
        size: int,
        timing: _Timing,
        clip: bytes = b"",
    ) -> str:
        text = None
        if ending_tracker is not None:
            try:
                if isinstance(stt, BatchSTT):  # streaming finish() is cheap: no reuse needed
                    text = await ending_tracker.text_covering(size - reuse_tolerance)
            finally:
                ending_tracker.close()  # queued turn checks are skipped, not decoded
        if text is None:
            started = time.perf_counter()
            ending.context = stt_context()  # now includes an unfinished previous part
            text = await ending.finish()
            timing.stt_s = time.perf_counter() - started
        if clip:
            path = await asyncio.to_thread(save_utterance, settings.stt.save_audio_dir, clip, text)
            logger.debug("saved clip %s", path.name)
        return text

    async def transcribe_so_far(pcm: bytes, wanted: Callable[[], bool]) -> str | None:
        """Text for everything heard so far in this utterance (for the turn detector)."""
        if isinstance(stt, BatchSTT):
            return await asyncio.to_thread(
                stt.run, pcm, fast=True, wanted=wanted, language=language
            )
        return last_partial  # streaming STT already keeps a running partial

    def early_speaker_check(checked: STTSession, audio: bytes) -> None:
        """Another voice still talking: stop its turn checks (each one is a transcription)."""

        async def run() -> None:
            result = await voice_check(audio)
            if result is not None and result.verdict == Verdict.OTHER and session is checked:
                logger.debug("other voice (score %.2f): turn checks stopped", result.score)
                close_tracker()

        task = asyncio.create_task(run())
        final_tasks.add(task)  # cancelled on disconnect
        task.add_done_callback(final_tasks.discard)

    def start_utterance() -> None:
        nonlocal session, tracker, last_partial, audio_bytes
        close_tracker()
        session, last_partial, audio_bytes = stt.create_session(context=stt_context()), "", 0
        session.language = language
        recorded.clear()
        if reply is not None and not reply.shown:
            reply.pause()  # user speaks again before seeing the reply: maybe a continuation
        if detector is None or not settings.turn.detector:
            return
        this_session = session
        started = time.perf_counter()

        async def on_complete(text: str) -> None:
            nonlocal session, tracker
            if session is not this_session:  # utterance already ended via speech_end/cancel
                return
            session, tracker = None, None
            log_event(
                logger,
                "PAUSE",
                "sentence complete: answering without waiting for silence",
                f"after {time.perf_counter() - started:.1f} s of speech",
            )
            await ws.send_json({"type": "turn_detected"})

            async def detected_text() -> str:
                return text

            timing = _Timing(audio_s=audio_bytes / BYTES_PER_S)
            end_utterance(detected_text, timing, bytes(recorded))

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
                if keep_audio:
                    recorded.extend(chunk)
                if tracker is not None:
                    tracker.add(chunk)
                early = EARLY_SPEAKER_CHECK_MS * STT_SAMPLE_RATE * 2 // 1000
                if (
                    tracker is not None
                    and speaker is not None
                    and speaker.enrolled
                    and audio_bytes - len(chunk) < early <= audio_bytes
                ):
                    early_speaker_check(session, bytes(recorded))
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
                    audio = bytes(recorded)
                    clip = audio if settings.stt.save_audio else b""
                    session, tracker = None, None
                    timing = _Timing(audio_s=size / BYTES_PER_S)
                    logger.debug("speech_end received (%.1f s of audio)", timing.audio_s)
                    end_utterance(
                        lambda e=ending, t=ending_tracker, s=size, m=timing, c=clip: final_text(
                            e, t, s, m, c
                        ),
                        timing,
                        audio,
                        ending_tracker.close if ending_tracker is not None else None,
                    )
                case "speech_cancel":
                    close_tracker()
                    session, last_partial = None, ""
                    if reply is not None and reply.paused:
                        reply.resume()  # misfire, not a continuation
                case "interrupt":
                    if reply is not None and reply.task is not None and not reply.task.done():
                        log_event(logger, "STOP", "user interrupted the reply")
                    cancel_reply()
                case "set_language":
                    requested = str(event.get("language") or "")
                    if not is_supported_language(requested):
                        message = f"unsupported language: {requested!r}"
                        await ws.send_json({"type": "error", "message": message})
                        continue
                    language = requested
                    log_event(logger, "CONNECT", f"language set to {language}")
                case "reset_speaker":
                    if speaker is None:
                        await ws.send_json({"type": "speaker", "event": "disabled", "score": None})
                        continue
                    speaker.reset()
                    log_event(logger, "VOICE", "reset: the next speaker becomes the user")
                    await ws.send_json({"type": "speaker", "event": "reset", "score": None})
                case other:
                    await ws.send_json({"type": "error", "message": f"unknown type: {other!r}"})
    except WebSocketDisconnect:
        pass
    finally:
        close_tracker()
        for task in list(final_tasks):
            task.cancel()
        cancel_reply()
        log_event(
            logger, "CONNECT", "disconnected", f"after {time.perf_counter() - connected_at:.0f} s"
        )
