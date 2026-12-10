import { setStatus } from './ui.js';
import { playbackCtx } from './audio.js';
import { loadSprites, startRenderer } from './mascot.js';
import { startVAD, startIdleTimer } from './vad.js';
import { connectWS } from './ws.js';

const startBtn = document.getElementById("start-btn");

startBtn.addEventListener("click", async () => {
    startBtn.disabled = true;
    setStatus("Loading mascot...");
    try {
        await loadSprites();
        startRenderer();
        setStatus("Loading VAD model...");
        await playbackCtx.resume();
        connectWS();
        await startVAD();
        setStatus("Listening...");
        startIdleTimer();
    } catch (err) {
        setStatus(`Error: ${err.message}`);
        console.error(err);
        startBtn.disabled = false;
    }
});
