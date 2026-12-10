import { ws } from './ws.js';
import { stopPlayback, isPlaying, float32ToInt16, setDropAudio } from './audio.js';
import { log, setStatus, clearPartial } from './ui.js';

const PREROLL_FRAMES = 12;   // ~384 ms
const REDEMPTION_MS = 500;
const IDLE_SUPPRESS_MS = 3000;

const VAD_ASSET_PATH = "https://cdn.jsdelivr.net/npm/@ricky0123/vad-web@0.0.31/dist/";
const ORT_WASM_PATH = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/";

const preRoll = [];
let vadInstance = null;
let isSpeaking = false;
let vadSuppressed = false;
let idleTimer = null;

// RMS gate: ignore speech below this volume (filters background talkers)
const MIN_SPEECH_RMS = 1500;

function preRollRMS() {
    if (preRoll.length === 0) return 0;
    const recent = preRoll.slice(-4); // last ~128ms
    let sumSq = 0, count = 0;
    for (const frame of recent) {
        for (let i = 0; i < frame.length; i++) {
            sumSq += frame[i] * frame[i];
            count++;
        }
    }
    return Math.sqrt(sumSq / count);
}

// Timing marks — exported as an object so ws.js can clear them
export const timing = {
    speechEnd: null,
    speechStart: null,
    turn: null,
};

export function startIdleTimer() {
    clearIdleTimer();
    idleTimer = setTimeout(() => {
        vadSuppressed = true;
        console.log("[VAD] suppressed (idle timeout)");
    }, IDLE_SUPPRESS_MS);
}

function clearIdleTimer() {
    if (idleTimer) { clearTimeout(idleTimer); idleTimer = null; }
}

function liftSuppression() {
    if (!vadSuppressed) return;
    vadSuppressed = false;
    console.log("[VAD] suppression lifted (real speech)");
}

function sendWs(data) {
    if (ws && ws.readyState === WebSocket.OPEN) {
        if (typeof data === "string") ws.send(data);
        else ws.send(data);
    }
}

function beginStreaming() {
    log(`[VAD start → ${performance.now().toFixed(0)} ms]`);
    timing.speechStart = performance.now();
    clearIdleTimer();
    setStatus("Hearing you...");
    sendWs(JSON.stringify({type: "speech_start"}));
    for (const chunk of preRoll) sendWs(chunk.buffer);
    preRoll.length = 0;
    isSpeaking = true;
}

export async function startVAD() {
    vadInstance = await vad.MicVAD.new({
        baseAssetPath: VAD_ASSET_PATH,
        onnxWASMBasePath: ORT_WASM_PATH,
        positiveSpeechThreshold: 0.96,
        negativeSpeechThreshold: 0.80,
        minSpeechFrames: 24,
        getStream: () => navigator.mediaDevices.getUserMedia({
            audio: {
                channelCount: 1,
                echoCancellation: true,
                noiseSuppression: true,
                autoGainControl: true,
            }
        }),
        redemptionMs: REDEMPTION_MS,

        onFrameProcessed: (_probs, frame) => {
            const pcm16 = float32ToInt16(frame);
            if (isSpeaking) {
                sendWs(pcm16.buffer);
            } else {
                preRoll.push(pcm16);
                if (preRoll.length > PREROLL_FRAMES) preRoll.shift();
            }
        },

        onSpeechStart: () => {
            const rms = preRollRMS();
            console.log("[VAD] speech_start", performance.now().toFixed(0),
                `rms=${rms.toFixed(0)}`, vadSuppressed ? "(suppressed)" : "");
            if (vadSuppressed) return;
            if (rms < MIN_SPEECH_RMS) {
                console.log("[VAD] below RMS threshold, ignoring");
                return;
            }
            beginStreaming();
        },

        onSpeechRealStart: () => {
            const rms = preRollRMS();
            console.log("[VAD] speech_real_start", performance.now().toFixed(0), `rms=${rms.toFixed(0)}`);
            if (vadSuppressed) {
                if (rms < MIN_SPEECH_RMS) {
                    console.log("[VAD] suppressed + below RMS, staying suppressed");
                    return;
                }
                liftSuppression();
                beginStreaming();
            }
            if (!isSpeaking && !vadSuppressed && rms >= MIN_SPEECH_RMS) {
                beginStreaming();
            }
            if (isPlaying) {
                stopPlayback();
                sendWs(JSON.stringify({type: "interrupt"}));
            }
        },

        onVADMisfire: () => {
            if (vadSuppressed || !isSpeaking) return;
            isSpeaking = false;
            clearPartial();
            setStatus("Listening...");
            sendWs(JSON.stringify({type: "speech_cancel"}));
            startIdleTimer();
        },

        onSpeechEnd: () => {
            console.log("[VAD] speech_end", performance.now().toFixed(0));
            if (!isSpeaking) return;
            log(`[VAD end → ${performance.now().toFixed(0)} ms]`);
            isSpeaking = false;
            timing.speechEnd = performance.now();
            timing.turn = timing.speechEnd;
            if (timing.speechStart !== null) {
                log(`[utterance ${(timing.speechEnd - timing.speechStart).toFixed(0)} ms, ` +
                    `incl. ${REDEMPTION_MS} ms silence wait]`);
                timing.speechStart = null;
            }
            setStatus("Processing...");
            setDropAudio(false);
            sendWs(JSON.stringify({type: "speech_end"}));
        },
    });
    vadInstance.start();
}
