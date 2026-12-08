import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.routers import talk
from app.services.llm import get_agent
from app.services.stt import get_stt
from app.services.turn import get_turn_detector

# Show our INFO logs (e.g. STT timing) in the uvicorn console; uvicorn only configures its own.
logging.basicConfig(level=logging.INFO, format="%(levelname)s:     %(name)s - %(message)s")


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Build models at startup instead of on the first /talk connection, so config errors
    # (missing model, missing OPENROUTER_API_KEY) show up immediately.
    await asyncio.to_thread(get_stt)
    get_agent()
    get_turn_detector()
    yield


app = FastAPI(lifespan=lifespan)
app.include_router(talk.router)


@app.get("/health")
async def health():
    return {"status": "ok"}


# Mounted last so API routes take priority; "/" serves frontend/index.html.
app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")
