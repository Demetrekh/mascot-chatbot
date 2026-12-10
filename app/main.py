import asyncio
import logging
import time
from contextlib import aclosing, asynccontextmanager

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.config import LLMProvider, settings
from app.logs import log_event, setup_logging
from app.routers import talk
from app.services.llm import get_agent, stream_reply
from app.services.speaker import get_speaker_encoder
from app.services.stt import get_stt
from app.services.tools.retriever import check_rag
from app.services.turn import get_turn_detector

setup_logging()

logger = logging.getLogger(__name__)

WARM_UP_TIMEOUT_S = 20


async def warm_up(stt, agent, detector) -> None:
    """First requests to hosted services are slow (connection setup, provider routing): ~8 s
    for the first LLM reply was seen. Make one tiny request each at startup instead. Failures
    only log a warning: the server still starts."""

    async def llm() -> None:
        started = time.perf_counter()
        stream = stream_reply(agent, "Hi!", thread_id="warm-up")  # separate memory thread
        async with aclosing(stream):
            async for _ in stream:
                break  # the first token is enough
        if detector is not None:
            await detector.is_complete("Hello there.")
        logger.debug("LLM warmed up in %.2f s", time.perf_counter() - started)

    for name, job in (("STT", asyncio.to_thread(stt.warm_up)), ("LLM", llm())):
        try:
            await asyncio.wait_for(job, WARM_UP_TIMEOUT_S)
        except TimeoutError:
            logger.warning("%s warm-up took over %d s; skipped", name, WARM_UP_TIMEOUT_S)
        except Exception:
            logger.exception("%s warm-up failed; the first request may be slow", name)


LOOP_LAG_WARN_MS = 250


async def watch_event_loop(interval_s: float = 0.1) -> None:
    """Warn when the event loop was blocked: meanwhile no audio is read from the browser, so
    speech_end arrives late and every delay after it grows. Something running in the loop
    itself, or a worker thread holding Python's GIL, shows up here."""
    while True:
        started = time.perf_counter()
        await asyncio.sleep(interval_s)
        lag_ms = (time.perf_counter() - started - interval_s) * 1000
        if lag_ms > LOOP_LAG_WARN_MS:
            logger.warning("event loop blocked for %.0f ms (incoming audio waits)", lag_ms)


def setup_summary() -> str:
    """The main switches, for the startup log."""
    echo = settings.llm.provider == LLMProvider.ECHO
    parts = [
        f"stt={settings.stt.provider}",
        f"llm={'echo' if echo else settings.openrouter.text_model}",
        f"turn detector {'on' if settings.turn.detector else 'off'}",
        f"speaker lock {'on' if settings.speaker.lock else 'off'}",
    ]
    return " · ".join(parts)


@asynccontextmanager
async def lifespan(_: FastAPI):
    started = time.perf_counter()
    log_event(logger, "APP", "starting: loading models ...")
    # Build models at startup instead of on the first /talk connection, so config errors
    # (missing model, missing OPENROUTER_API_KEY) show up immediately.
    stt = await asyncio.to_thread(get_stt)
    agent = get_agent()
    detector = get_turn_detector()
    await asyncio.to_thread(get_speaker_encoder)  # SPEAKER_LOCK: download/load the voice model
    checks = [warm_up(stt, agent, detector)]
    if settings.llm.provider != LLMProvider.ECHO:  # echo mode has no tools
        checks.append(check_rag())
    await asyncio.gather(*checks)
    log_event(logger, "APP", f"ready · {setup_summary()}", f"{time.perf_counter() - started:.1f} s")
    watchdog = asyncio.create_task(watch_event_loop())
    yield
    watchdog.cancel()


app = FastAPI(lifespan=lifespan)
app.include_router(talk.router)


@app.get("/health")
async def health():
    return {"status": "ok"}


# Mounted last so API routes take priority; "/" serves frontend/index.html.
app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")
