import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.routers import talk
from app.services.llm import get_agent
from app.services.stt import get_stt


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Build models at startup instead of on the first /talk connection, so config errors
    # (missing model, missing OPENROUTER_API_KEY) show up immediately.
    await asyncio.to_thread(get_stt)
    get_agent()
    yield


app = FastAPI(lifespan=lifespan)
app.include_router(talk.router)


@app.get("/health")
async def health():
    return {"status": "ok"}


# Mounted last so API routes take priority; "/" serves frontend/index.html.
app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")
