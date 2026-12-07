from fastapi import FastAPI

from app.routers import talk

app = FastAPI()
app.include_router(talk.router)


@app.get("/")
async def root():
    return {"message": "Welcome to mascot-chatbot"}
