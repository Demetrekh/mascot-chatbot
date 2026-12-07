"""/talk WebSocket: bidirectional voice channel between browser and backend.

Protocol
  client -> server
    binary                      utterance audio from browser VAD (PCM16, 16 kHz, mono)
    {"type": "interrupt"}       user barged in; cancel current reply
  server -> client
    {"type": "transcript", "text": str}
    {"type": "emotion", "value": str}   sent before the audio of each sentence
    binary                      TTS audio chunk (PCM, 24 kHz, mono), one per sentence
    {"type": "turn_end"}
"""

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

router = APIRouter(tags=["talk"])


@router.websocket("/talk")
async def talk(ws: WebSocket) -> None:
    await ws.accept()
    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break
            if msg.get("bytes") is not None:
                # TODO: STT -> LLM stream (split by sentence) -> TTS -> send emotion + audio
                await ws.send_json({"type": "turn_end"})
            elif msg.get("text") is not None:
                # TODO: handle control messages ({"type": "interrupt"})
                pass
    except WebSocketDisconnect:
        pass
