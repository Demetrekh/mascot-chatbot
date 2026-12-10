"""Deepgram streaming STT — true real-time transcription over WebSocket.

Unlike batch providers (Whisper), Deepgram processes audio *as it arrives*.
By speech_end most of the transcript is already available, so the final wait is short.

How a session works:
- Its socket is opened *before* the utterance: each session takes a spare socket that was opened
  (and kept alive) in the background, and starts the next spare. So audio streams live from the
  first frame instead of queueing behind a TLS handshake and arriving in a late burst.
- feed() only queues audio, so it never blocks the /talk receive loop.
- finish() sends `CloseStream` and waits until Deepgram closes the socket: Deepgram then has
  processed *all* audio and sent every final result. (Waiting only for the `Finalize` answer
  returned transcripts cut off after the first words: that answer is not guaranteed to cover
  all buffered audio.)
"""

import asyncio
import json
import logging
import time
from contextlib import suppress
from urllib.parse import urlencode

import websockets

from app.config import settings
from app.services.audio import DEFAULT_GATE_RMS, MIN_ACTIVE_RATIO, MIN_SPEECH_MS, rms
from app.services.stt.base import STT, STTSession

logger = logging.getLogger(__name__)

_DG_WS = "wss://api.deepgram.com/v1/listen"
_CLOSE_TIMEOUT_S = 3.0  # finish(): max wait for Deepgram to flush results and close
_KEEPALIVE_S = 5.0  # Deepgram closes a socket after ~10 s without audio or KeepAlive
_SPARE_MAX_IDLE_S = 300.0  # close an unused spare socket after this long (reopened on demand)

# Session and spare tasks run in the background; keep them referenced until done.
_background: set[asyncio.Task] = set()


def _spawn(coro) -> asyncio.Task:
    task = asyncio.create_task(coro)
    _background.add(task)
    task.add_done_callback(_background.discard)
    return task


async def _connect(url: str, headers: dict[str, str], why: str):
    t0 = time.perf_counter()
    ws = await websockets.connect(url, additional_headers=headers)
    logger.info("deepgram: %s socket open in %.0f ms", why, (time.perf_counter() - t0) * 1000)
    return ws


class DeepgramSTT(STT):
    def __init__(self, *, api_key: str, model: str, language: str) -> None:
        params = {
            "encoding": "linear16",
            "sample_rate": "16000",
            "channels": "1",
            "model": model,
            "interim_results": "true",
            "punctuate": "true",
            "endpointing": "false",  # we rely on browser VAD, not Deepgram's
        }
        if language:
            params["language"] = language
        self._url = f"{_DG_WS}?{urlencode(params)}"
        self._headers = {"Authorization": f"Token {api_key}"}
        self._spare: _Spare | None = None  # created lazily: needs the running event loop

    async def warm_up(self) -> None:
        # Without this the first utterance after start (or a long idle) connects on demand.
        if self._spare is None or not self._spare.alive:
            self._spare = _Spare(self._url, self._headers)

    def create_session(self) -> STTSession:
        spare, self._spare = self._spare, _Spare(self._url, self._headers)
        return _DeepgramSession(spare, self._url, self._headers)


class _Spare:
    """A Deepgram socket opened ahead of time and kept alive until a session takes it.
    Auto-reconnects when the idle timer expires so the first turn after a long pause is fast."""

    def __init__(self, url: str, headers: dict[str, str]) -> None:
        self._url, self._headers = url, headers
        self._ws: asyncio.Future = asyncio.get_running_loop().create_future()
        self._ws.add_done_callback(lambda f: f.cancelled() or f.exception())
        self._task = _spawn(self._hold())

    def _reset_future(self) -> None:
        self._ws = asyncio.get_running_loop().create_future()
        self._ws.add_done_callback(lambda f: f.cancelled() or f.exception())

    async def _hold(self) -> None:
        while True:
            try:
                ws = await _connect(self._url, self._headers, "spare")
            except Exception as exc:  # noqa: BLE001 - handed to take(), which logs it
                self._ws.set_exception(exc)
                return
            if not self._ws.done():
                self._ws.set_result(ws)
            idle = 0.0
            try:
                while idle < _SPARE_MAX_IDLE_S:
                    await asyncio.sleep(_KEEPALIVE_S)
                    idle += _KEEPALIVE_S
                    await ws.send(json.dumps({"type": "KeepAlive"}))
                await ws.close()
            except websockets.ConnectionClosed:
                pass
            logger.info("deepgram: spare socket expired, reconnecting")
            self._reset_future()

    @property
    def alive(self) -> bool:
        """Still connecting or open (not failed, and not closed after idling)."""
        return not self._task.done()

    async def take(self):
        """The open socket (its keep-alive stops), or raises if it could not be opened."""
        ws = await self._ws
        self._task.cancel()
        await asyncio.wait([self._task])
        return ws


class _DeepgramSession(STTSession):
    """One utterance. Must be created inside the running event loop."""

    def __init__(self, spare: _Spare | None, url: str, headers: dict[str, str]) -> None:
        self._url, self._headers = url, headers
        self._audio: asyncio.Queue[bytes | None] = asyncio.Queue()  # None = end of utterance
        self._finals: list[str] = []  # finalized segments (is_final=true)
        self._interim: str = ""  # latest interim (replaced on each update)
        self._done = asyncio.Event()  # all results received (socket closed) or session failed
        self._active_chunks = 0  # chunks above noise gate threshold
        self._total_chunks = 0
        self._task = _spawn(self._run(spare))

    # -- connection ---------------------------------------------------------

    async def _open(self, spare: _Spare | None):
        if spare is not None:
            try:
                ws = await spare.take()
                if ws.close_code is None:
                    return ws
                logger.info("deepgram: spare socket was closed, reconnecting")
            except Exception:
                logger.warning("deepgram: spare socket failed, reconnecting", exc_info=True)
        return await _connect(self._url, self._headers, "new")

    async def _run(self, spare: _Spare | None) -> None:
        """Stream queued audio, then CloseStream and read results until Deepgram closes."""
        ws = reader = None
        try:
            ws = await self._open(spare)
            reader = asyncio.create_task(self._reader(ws))
            while (chunk := await self._audio.get()) is not None:
                await ws.send(chunk)
            await ws.send(json.dumps({"type": "CloseStream"}))
            await reader  # ends when Deepgram has sent every result and closed the socket
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("deepgram session failed")
        finally:
            self._done.set()  # never leave finish() waiting
            if reader is not None:
                reader.cancel()
            if ws is not None:
                with suppress(Exception):
                    await ws.close()

    async def _reader(self, ws) -> None:
        """Read Deepgram JSON messages and update transcript state."""
        try:
            async for raw in ws:
                msg = json.loads(raw)
                if msg.get("type") != "Results":
                    logger.debug("deepgram non-result: %s", msg.get("type"))
                    continue
                alt = msg.get("channel", {}).get("alternatives", [{}])[0]
                text = alt.get("transcript", "")
                if msg.get("is_final", False):
                    if text:
                        self._finals.append(text)
                    self._interim = ""
                else:
                    self._interim = text
        except websockets.ConnectionClosed:
            logger.debug("deepgram ws closed abnormally")

    def _current_transcript(self) -> str:
        parts = list(self._finals)
        if self._interim:
            parts.append(self._interim)
        return " ".join(parts).strip()

    # -- STTSession interface -----------------------------------------------

    async def feed(self, chunk: bytes) -> str | None:
        self._total_chunks += 1
        if rms(chunk) >= DEFAULT_GATE_RMS:
            self._active_chunks += 1
        self._audio.put_nowait(chunk)
        return self._current_transcript() or None

    def _has_enough_speech(self) -> bool:
        if self._total_chunks == 0:
            return False
        active_ms = self._active_chunks * 32
        ratio = self._active_chunks / self._total_chunks
        if active_ms < MIN_SPEECH_MS or ratio < MIN_ACTIVE_RATIO:
            logger.info(
                "deepgram: rejected by speech filter (active=%d ms, ratio=%.2f)",
                active_ms,
                ratio,
            )
            return False
        return True

    async def finish(self) -> str:
        t0 = time.perf_counter()
        before = self._current_transcript()
        self._audio.put_nowait(None)
        try:
            await asyncio.wait_for(self._done.wait(), _CLOSE_TIMEOUT_S)
        except TimeoutError:
            logger.warning("deepgram: results not complete after %.1f s", _CLOSE_TIMEOUT_S)
        if settings.stt.audio_filter and not self._has_enough_speech():
            return ""
        result = self._current_transcript()
        logger.info(
            "deepgram finish: %.0f ms, at speech_end=%r final=%r",
            (time.perf_counter() - t0) * 1000,
            before[:80],
            result[:120],
        )
        return result

    def cancel(self) -> None:
        self._task.cancel()
