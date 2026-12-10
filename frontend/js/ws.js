import { queueAudio, clearAudio, onTurnEnd } from './audio.js';
import { log, setStatus, showPartial, commitFinal, appendReplyChunk, finalizeReply, clearReply } from './ui.js';
import { setEmotion } from './mascot.js';
import { startIdleTimer, timing } from './vad.js';

const wsProto = location.protocol === "https:" ? "wss:" : "ws:";
const WS_URL = `${wsProto}//${location.host}/talk`;
const RECONNECT_DELAY_MS = 2000;

export let ws = null;
let reconnectTimer = null;

export function connectWS() {
    if (reconnectTimer) { clearTimeout(reconnectTimer); reconnectTimer = null; }

    ws = new WebSocket(WS_URL);
    ws.binaryType = "arraybuffer";

    ws.onopen = () => setStatus("Connected - listening...");

    ws.onerror = (err) => {
        console.error("WebSocket error:", err);
        log("Connection error", "msg-info");
    };

    ws.onclose = () => {
        setStatus("Disconnected, reconnecting...");
        reconnectTimer = setTimeout(connectWS, RECONNECT_DELAY_MS);
    };

    ws.onmessage = (event) => {
        if (event.data instanceof ArrayBuffer) {
            if (timing.speechEnd !== null) {
                log(`first audio: ${Math.round(performance.now() - timing.speechEnd)} ms after speech end`);
                timing.speechEnd = null;
            }
            queueAudio(event.data);
            return;
        }

        const msg = JSON.parse(event.data);
        switch (msg.type) {
            case "transcript":
                console.log("[WS] transcript received", performance.now().toFixed(0), msg);
                if (timing.speechEnd !== null)
                    log(`[transcript in ${(performance.now() - timing.speechEnd).toFixed(0)} ms]`);
                if (msg.final) commitFinal(msg.text);
                else showPartial(msg.text);
                break;

            case "reply":
                if (msg.final) {
                    finalizeReply(msg.text);
                } else {
                    if (timing.turn !== null) {
                        log(`[first reply text in ${(performance.now() - timing.turn).toFixed(0)} ms]`);
                        timing.turn = null;
                    }
                    appendReplyChunk(msg.text);
                }
                break;

            case "reply_cancel":
                clearReply();
                clearAudio();
                break;

            case "emotion":
                setEmotion(msg.value);
                log(`[emotion: ${msg.value}]`);
                break;

            case "error":
                log(`Error: ${msg.message}`, "msg-info");
                console.error("Server error:", msg.message);
                break;

            case "turn_end":
                onTurnEnd();
                setStatus("Listening...");
                startIdleTimer();
                break;
        }
    };
}
