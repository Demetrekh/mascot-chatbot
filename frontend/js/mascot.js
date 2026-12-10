import { ttsAnalyser, freqData, ttsBinWidth, isPlaying } from './audio.js';

const MASCOT_NAME = "tiko";
const CANVAS_SIZE = 512;
const mascotCanvas = document.getElementById("mascot-canvas");
const ctx2d = mascotCanvas.getContext("2d");
const sprites = {};

export let currentEmotion = "neutral";
export function setEmotion(e) { currentEmotion = e; }

let currentMouth = "X";
let currentEyes = "open";
let blinkUntil = 0;

const SPRITE_KEYS = [
    "base",
    "eyes_open", "eyes_closed", "eyes_happy", "eyes_think",
    "mouth_X", "mouth_A", "mouth_B", "mouth_C", "mouth_D",
    "mouth_E", "mouth_F", "mouth_G", "mouth_H", "mouth_smile"
];

export function loadSprites() {
    return Promise.all(SPRITE_KEYS.map(key => new Promise((resolve, reject) => {
        const img = new Image();
        img.src = `/mascots/${MASCOT_NAME}/png/${key}.png`;
        img.onload = () => { sprites[key] = img; resolve(); };
        img.onerror = () => reject(new Error(`Failed to load ${key}`));
    })));
}

// ── Viseme detection from TTS audio frequencies ─────────────
const FREQ_BANDS = [
    {start: 50, end: 200},
    {start: 200, end: 400},
    {start: 400, end: 800},
    {start: 800, end: 1500},
    {start: 1500, end: 2500},
    {start: 2500, end: 4000},
    {start: 4000, end: 8000},
];

function detectViseme() {
    ttsAnalyser.getByteFrequencyData(freqData);
    const bands = FREQ_BANDS.map(({start, end}) => {
        const lo = Math.round(start / ttsBinWidth);
        const hi = Math.min(Math.round(end / ttsBinWidth), freqData.length - 1);
        let sum = 0;
        for (let i = lo; i <= hi; i++) sum += freqData[i];
        return (sum / (hi - lo + 1)) / 255;
    });
    const volume = bands.reduce((a, b) => a + b, 0) / bands.length;
    let weightedSum = 0, totalEnergy = 0;
    for (let i = 0; i < freqData.length; i++) {
        const e = freqData[i] / 255;
        weightedSum += i * ttsBinWidth * e;
        totalEnergy += e;
    }
    const centroid = totalEnergy > 0 ? weightedSum / totalEnergy : 0;

    if (volume < 0.04) return "X";
    if (volume < 0.10) return "A";
    if (centroid > 3500) return volume > 0.25 ? "B" : "G";
    if (centroid > 2000) return volume > 0.30 ? "C" : "B";
    if (centroid > 1000) return volume > 0.35 ? "D" : "E";
    return volume > 0.25 ? "E" : "F";
}

// ── Blink timer ─────────────────────────────────────────────
function scheduleBlink() {
    const delay = 2000 + Math.random() * 4000;
    setTimeout(() => {
        blinkUntil = performance.now() + 150;
        scheduleBlink();
    }, delay);
}

// ── Render loop (runs at display refresh rate) ──────────────
function renderMascot() {
    requestAnimationFrame(renderMascot);
    currentMouth = isPlaying ? detectViseme() : (currentEmotion === "happy" ? "smile" : "X");
    const now = performance.now();
    if (now < blinkUntil) {
        currentEyes = "closed";
    } else {
        switch (currentEmotion) {
            case "happy": case "excited": currentEyes = "happy"; break;
            case "thinking": case "curious": currentEyes = "think"; break;
            default: currentEyes = "open";
        }
    }
    ctx2d.clearRect(0, 0, CANVAS_SIZE, CANVAS_SIZE);
    const base = sprites["base"];
    const eyes = sprites[`eyes_${currentEyes}`];
    const mouth = sprites[`mouth_${currentMouth}`];
    if (base) ctx2d.drawImage(base, 0, 0, CANVAS_SIZE, CANVAS_SIZE);
    if (eyes) ctx2d.drawImage(eyes, 0, 0, CANVAS_SIZE, CANVAS_SIZE);
    if (mouth) ctx2d.drawImage(mouth, 0, 0, CANVAS_SIZE, CANVAS_SIZE);
}

export function startRenderer() {
    renderMascot();
    scheduleBlink();
}
