import { log } from './ui.js';

export const playbackCtx = new AudioContext({sampleRate: 24000});

// AnalyserNode for viseme detection: all TTS audio routes through it
export const ttsAnalyser = playbackCtx.createAnalyser();
ttsAnalyser.fftSize = 2048;
ttsAnalyser.smoothingTimeConstant = 0.4;
ttsAnalyser.connect(playbackCtx.destination);
export const freqData = new Uint8Array(ttsAnalyser.frequencyBinCount);
export const ttsBinWidth = playbackCtx.sampleRate / ttsAnalyser.fftSize;

const scheduled = new Set();
export let isPlaying = false;
let nextTime = 0;
export let dropAudio = false;
let drainTimer = null;

const DRAIN_WAIT_MS = 600;
const START_LEAD_S = 0.03;

export function setDropAudio(v) { dropAudio = v; }

/** Convert Float32Array (-1..1) → Int16Array (-32768..32767) */
export function float32ToInt16(float32) {
    const int16 = new Int16Array(float32.length);
    for (let i = 0; i < float32.length; i++) {
        const s = Math.max(-1, Math.min(1, float32[i]));
        int16[i] = s < 0 ? s * 32768 : s * 32767;
    }
    return int16;
}

/** Schedule a PCM16 24kHz mono chunk right after the audio already scheduled. */
export function queueAudio(pcm16Bytes) {
    if (dropAudio) {
        console.warn("[audio] dropping chunk, dropAudio=true");
        return;
    }
    const int16 = new Int16Array(pcm16Bytes);
    const float32 = new Float32Array(int16.length);
    for (let i = 0; i < int16.length; i++) {
        float32[i] = int16[i] / 32768;
    }
    if (drainTimer) { clearTimeout(drainTimer); drainTimer = null; }
    const buffer = playbackCtx.createBuffer(1, float32.length, 24000);
    buffer.copyToChannel(float32, 0);
    const source = playbackCtx.createBufferSource();
    source.buffer = buffer;
    source.connect(ttsAnalyser);
    const startAt = Math.max(nextTime, playbackCtx.currentTime + START_LEAD_S);
    source.start(startAt);
    nextTime = startAt + buffer.duration;
    scheduled.add(source);
    source.onended = () => {
        scheduled.delete(source);
        if (scheduled.size === 0 && isPlaying && !drainTimer) {
            drainTimer = setTimeout(finishPlayback, DRAIN_WAIT_MS);
        }
    };
    isPlaying = true;
}

export function finishPlayback() {
    console.log("[audio] finishPlayback, scheduled:", scheduled.size);
    isPlaying = false;
    drainTimer = null;
}

export function clearAudio() {
    if (drainTimer) { clearTimeout(drainTimer); drainTimer = null; }
    for (const source of scheduled) {
        source.onended = null;
        try { source.stop(); } catch (_) {}
    }
    scheduled.clear();
    nextTime = 0;
    isPlaying = false;
}

export function stopPlayback() {
    clearAudio();
    dropAudio = true;
}

/** Handle turn_end audio cleanup. */
export function onTurnEnd() {
    dropAudio = false;
    if (drainTimer) { clearTimeout(drainTimer); drainTimer = null; }
    if (scheduled.size === 0) finishPlayback();
}
