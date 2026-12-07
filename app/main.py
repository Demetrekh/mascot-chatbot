import asyncio
from contextlib import asynccontextmanager
from fastapi.staticfiles import StaticFiles
from fastapi import FastAPI

from app.routers import talk
from app.services.stt import get_stt


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Load the STT model at startup instead of on the first /talk connection.
    await asyncio.to_thread(get_stt)
    yield


app = FastAPI(lifespan=lifespan)
app.include_router(talk.router)


@app.get("/")
async def root():
    return {"message": "Welcome to mascot-chatbot"}


app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")