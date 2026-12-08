"""/talk WebSocket: bidirectional voice channel between browser and backend.

Protocol
  client -> server
    {"type": "speech_start"}    VAD detected speech; starts a new utterance
    binary                      audio chunks while speaking (PCM16, 16 kHz, mono)
    {"type": "speech_end"}      VAD detected end of speech; triggers the reply
    {"type": "speech_cancel"}   VAD misfire; drop the current utterance, no reply
    {"type": "interrupt"}       user barged in; cancel current reply
  server -> client
    {"type": "transcript", "text": str, "final": bool}
        final=false: partial, 0..n per utterance (streaming STT, or STT_PARTIALS=true for batch);
                     may change between updates, so clients replace rather than append.
        final=true:  exactly once per utterance, after speech_end.
    {"type": "emotion", "value": str}                    sent before the audio of each sentence
    binary                                               TTS audio chunk, one per sentence
    {"type": "turn_end"}
    {"type": "error", "message": str}
Audio arriving without speech_start implicitly starts an utterance.
"""

import json
from typing import Annotated

from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect

from app.services.stt import STT, STTSession, get_stt

router = APIRouter(tags=["talk"])


@router.websocket("/talk")
async def talk(ws: WebSocket, stt: Annotated[STT, Depends(get_stt)]) -> None:
    await ws.accept()
    session: STTSession | None = None
    last_partial = ""
    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break

            if (chunk := msg.get("bytes")) is not None:
                if session is None:
                    session, last_partial = stt.create_session(), ""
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
                    session, last_partial = stt.create_session(), ""
                case "speech_end":
                    if session is None:
                        continue
                    text = await session.finish()
                    session = None
                    await ws.send_json({"type": "transcript", "text": text, "final": True})
                    # TODO: LLM stream (split by sentence) -> TTS -> send emotion + audio
                    await ws.send_json({"type": "turn_end"})
                case "speech_cancel":
                    session, last_partial = None, ""
                case "interrupt":
                    pass  # TODO: cancel in-flight LLM/TTS once they exist
                case other:
                    await ws.send_json({"type": "error", "message": f"unknown type: {other!r}"})
    except WebSocketDisconnect:
        pass
