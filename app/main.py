import asyncio
import logging
import time
from contextlib import aclosing, asynccontextmanager

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.routers import talk
from app.services.llm import get_agent, stream_reply
from app.services.speaker import get_speaker_encoder
from app.services.stt import get_stt
from app.services.turn import get_turn_detector

# Show our INFO logs (e.g. STT timing) in the uvicorn console; uvicorn only configures its own.
logging.basicConfig(level=logging.INFO, format="%(levelname)s:     %(name)s - %(message)s")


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
        logger.info("LLM warmed up in %.2f s", time.perf_counter() - started)

    for name, job in (("STT", asyncio.to_thread(stt.warm_up)), ("LLM", llm())):
        try:
            await asyncio.wait_for(job, WARM_UP_TIMEOUT_S)
        except TimeoutError:
            logger.warning("%s warm-up took over %d s; skipped", name, WARM_UP_TIMEOUT_S)
        except Exception:
            logger.exception("%s warm-up failed; the first request may be slow", name)


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Build models at startup instead of on the first /talk connection, so config errors
    # (missing model, missing OPENROUTER_API_KEY) show up immediately.
    stt = await asyncio.to_thread(get_stt)
    agent = get_agent()
    detector = get_turn_detector()
    await asyncio.to_thread(get_speaker_encoder)  # SPEAKER_LOCK: download/load the voice model
    await warm_up(stt, agent, detector)
    yield


app = FastAPI(lifespan=lifespan)
app.include_router(talk.router)


@app.get("/health")
async def health():
    return {"status": "ok"}


# Mounted last so API routes take priority; "/" serves frontend/index.html.
app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")
