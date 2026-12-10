import asyncio
import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.config import settings
from app.routers import talk
from app.services.llm import get_agent
from app.services.stt import get_stt
from app.services.tts import get_tts

# Show our own INFO logs (stage timings etc.). Uvicorn only configures its own loggers, so without
# this everything under "app." below WARNING is dropped. Library loggers stay at their defaults.
_app_logger = logging.getLogger("app")
_app_logger.setLevel(logging.INFO)
if not _app_logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    _app_logger.addHandler(_handler)


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Build models at startup instead of on the first /talk connection, so config errors
    # (missing model, missing OPENROUTER_API_KEY) show up immediately. Each step is logged so a
    # slow one (model download, torch import) is visible instead of a silent "waiting for startup".
    for name, build in (("STT", get_stt), ("TTS", get_tts), ("LLM agent", get_agent)):
        t0 = time.perf_counter()
        _app_logger.info("startup: loading %s (%s)...", name, _provider(name))
        await asyncio.to_thread(build)  # Kokoro loads + warms up here, not on the first reply
        _app_logger.info("startup: %s ready in %.1f s", name, time.perf_counter() - t0)
    yield


def _provider(name: str) -> str:
    return {"STT": settings.stt.provider, "TTS": settings.tts.provider}.get(
        name, settings.llm.provider
    )


app = FastAPI(lifespan=lifespan)
app.include_router(talk.router)


@app.get("/health")
async def health():
    return {"status": "ok"}


# Mascot sprites (PNG/SVG/rig.json) served at /mascots/<name>/...
app.mount("/mascots", StaticFiles(directory="mascots"), name="mascots")
# Mounted last so API routes take priority; "/" serves frontend/index.html.
app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")
