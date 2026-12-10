"""Server-side audio preprocessing: noise gate + spectral noise reduction.

Runs between the browser's raw PCM and the STT provider, cleaning audio that
the browser's Web Audio API filters couldn't handle (background voices, etc.).

All audio is PCM16, 16 kHz, mono (matching STT_SAMPLE_RATE).
"""

import logging

import numpy as np

from app.config import STT_SAMPLE_RATE

logger = logging.getLogger(__name__)

# ── RMS noise gate (per-chunk, streaming-safe) ──────────────────────────

# Int16 range is -32768..32767.  The browser already applies noiseSuppression
# and autoGainControl, so raw room tone is largely gone by the time audio
# arrives here.  A low threshold catches only near-silence; a higher one
# (the old default of 80) interfered with browser-filtered quiet speech.
DEFAULT_GATE_RMS = 350


def rms(pcm: bytes) -> float:
    """RMS energy of a PCM16 mono chunk."""
    samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
    if len(samples) == 0:
        return 0.0
    return float(np.sqrt(np.mean(samples**2)))


def noise_gate(pcm: bytes, threshold: float = DEFAULT_GATE_RMS) -> bytes:
    """Replace a chunk with silence if its RMS is below *threshold*."""
    if rms(pcm) < threshold:
        return b"\x00" * len(pcm)
    return pcm


# ── Spectral noise reduction (full buffer, used before final STT) ───────

_nr_warmed = False


def reduce_noise(pcm: bytes) -> bytes:
    """Apply spectral-gating noise reduction to a complete PCM16 buffer.

    Uses noisereduce's stationary noise reduction: effective against hum, fan
    noise, and low-level bleed.  For strong background voices, the RMS gate
    and minimum-duration filter catch what this misses.
    """
    import noisereduce as nr

    samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
    if len(samples) < STT_SAMPLE_RATE // 4:  # < 250 ms, too short
        return pcm
    cleaned = nr.reduce_noise(
        y=samples,
        sr=STT_SAMPLE_RATE,
        stationary=True,
        prop_decrease=0.8,
    )
    return np.clip(cleaned, -32768, 32767).astype(np.int16).tobytes()


def warm_up_noise_reduction() -> None:
    """Run a throwaway reduce_noise to pay the import + JIT cost once."""
    global _nr_warmed
    if _nr_warmed:
        return
    dummy = np.zeros(STT_SAMPLE_RATE, dtype=np.int16).tobytes()  # 1 s silence
    reduce_noise(dummy)
    _nr_warmed = True
    logger.info("noisereduce warmed up")


# ── Minimum utterance filter ────────────────────────────────────────────

# Minimum duration of "loud enough" audio to consider an utterance real speech.
MIN_SPEECH_MS = 500
# Fraction of chunks that must be above the gate threshold.
MIN_ACTIVE_RATIO = 0.15
# Chunk size for the activity scan (matches the browser's 32 ms frames).
_SCAN_CHUNK = STT_SAMPLE_RATE * 2 // 1000 * 32  # bytes per 32 ms


def is_speech(pcm: bytes, gate_threshold: float = DEFAULT_GATE_RMS) -> bool:
    """Quick check: does the buffer contain enough active audio to be real speech?
    Returns False for short noise bursts and quiet background bleed."""
    if len(pcm) < _SCAN_CHUNK * 2:
        return False
    active_chunks = 0
    total_chunks = 0
    rms_sum = 0.0
    for i in range(0, len(pcm) - _SCAN_CHUNK + 1, _SCAN_CHUNK):
        total_chunks += 1
        chunk_rms = rms(pcm[i : i + _SCAN_CHUNK])
        rms_sum += chunk_rms
        if chunk_rms >= gate_threshold:
            active_chunks += 1
    if total_chunks == 0:
        return False
    active_ms = active_chunks * 32
    active_ratio = active_chunks / total_chunks
    avg_rms = rms_sum / total_chunks
    logger.info(
        "audio filter: active=%d ms, ratio=%.2f, avg_rms=%.0f (threshold: rms=%d, ms=%d, ratio=%.0f%%)",
        active_ms,
        active_ratio,
        avg_rms,
        gate_threshold,
        MIN_SPEECH_MS,
        MIN_ACTIVE_RATIO * 100,
    )
    return active_ms >= MIN_SPEECH_MS and active_ratio >= MIN_ACTIVE_RATIO
