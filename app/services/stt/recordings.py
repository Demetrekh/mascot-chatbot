"""Save utterances (STT_SAVE_AUDIO) as test clips for scripts/bench_stt.py.

Each utterance becomes <time>.wav (PCM16, 16 kHz, mono) plus <time>.txt holding what STT heard.
Edit the .txt to what was actually said: it is the reference the benchmark scores against.
"""

import time
import wave
from pathlib import Path

from app.config import STT_SAMPLE_RATE


def save_utterance(directory: str, pcm: bytes, heard: str) -> Path:
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    stem = folder / time.strftime("%Y%m%d-%H%M%S")
    if stem.with_suffix(".wav").exists():  # two utterances in the same second
        stem = folder / f"{stem.name}-{time.perf_counter_ns() % 10_000:04d}"
    with wave.open(str(stem.with_suffix(".wav")), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(STT_SAMPLE_RATE)
        wav.writeframes(pcm)
    stem.with_suffix(".txt").write_text(heard + "\n", encoding="utf-8")
    return stem.with_suffix(".wav")


def load_clips(directory: str) -> list[tuple[Path, bytes, str]]:
    """(wav path, PCM16 bytes, reference text) for every .wav that has a .txt next to it."""
    clips = []
    for wav_path in sorted(Path(directory).glob("*.wav")):
        txt = wav_path.with_suffix(".txt")
        if not txt.exists():
            continue
        with wave.open(str(wav_path), "rb") as wav:
            if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (
                1,
                2,
                STT_SAMPLE_RATE,
            ):
                continue  # not our format
            pcm = wav.readframes(wav.getnframes())
        clips.append((wav_path, pcm, txt.read_text(encoding="utf-8").strip()))
    return clips
