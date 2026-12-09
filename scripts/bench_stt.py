"""Compare STT models on your own clips: accuracy (word error rate) and speed.

1. Record clips: STT_SAVE_AUDIO=true in .env, restart, talk normally. Each utterance is saved to
   recordings/ as .wav + .txt (what STT heard). Fix every .txt to what you actually said.
2. Run:  uv run python scripts/bench_stt.py whisper:small.en parakeet openrouter
   Optional: --clips <folder> (default: recordings), --language <code> (e.g. ka; default
   STT_LANGUAGE). Compare hosted models: openrouter:<model id> openrouter:<other model id>.

Models: whisper:<size> (faster-whisper, int8, settings from STT_WHISPER_*), parakeet
(STT_PARAKEET_*), openrouter[:<model id>] (hosted, STT_OPENROUTER_*; uses OPENROUTER_API_KEY,
costs a little). Each model is loaded and warmed up before timing; clips run one by one.
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run from anywhere

from app.config import settings
from app.services.stt.base import BatchSTT
from app.services.stt.filters import normalize
from app.services.stt.recordings import load_clips


def word_errors(reference: str, hypothesis: str) -> tuple[int, int]:
    """(edit distance in words, number of reference words), case and punctuation ignored."""
    ref, hyp = normalize(reference).split(), normalize(hypothesis).split()
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (r != h))
    return row[-1], len(ref)


def build(spec: str) -> BatchSTT:
    cfg = settings.stt
    name, _, arg = spec.partition(":")
    if name == "whisper":
        from app.services.stt.whisper_stt import FasterWhisperSTT

        return FasterWhisperSTT(
            model_size=arg or cfg.whisper_model,
            device=cfg.whisper_device,
            compute_type=cfg.whisper_compute_type,
            language=cfg.language,
            download_root=cfg.whisper_download_root,
            vad_filter=cfg.whisper_vad_filter,
            beam_size=cfg.whisper_beam_size,
            cpu_threads=cfg.whisper_cpu_threads,
        )
    if name == "parakeet":
        from app.services.stt.parakeet_stt import ParakeetSTT

        return ParakeetSTT(
            model=cfg.parakeet_model,
            path=cfg.parakeet_path,
            quantization=cfg.parakeet_quantization,
            cpu_threads=cfg.parakeet_cpu_threads,
        )
    if name == "openrouter":
        from app.services.stt import _openrouter

        if arg:
            cfg = cfg.model_copy(update={"openrouter_model": arg, "openrouter_language_models": ""})
        stt = _openrouter(cfg, with_fallback=False)  # measure OpenRouter itself
        stt.transcribe(bytes(32_000))  # warm-up: opens the HTTPS connection
        return stt
    raise SystemExit(
        f"unknown model {spec!r}: use whisper:<size>, parakeet or openrouter[:<model>]"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("models", nargs="+", help="e.g. whisper:small.en whisper:base.en parakeet")
    parser.add_argument("--clips", default=settings.stt.save_audio_dir)
    parser.add_argument("--language", default="", help="e.g. ka (default: STT_LANGUAGE)")
    parser.add_argument("-v", "--verbose", action="store_true", help="show every transcript")
    args = parser.parse_args()

    clips = load_clips(args.clips)
    if not clips:
        raise SystemExit(f"no .wav + .txt pairs in {args.clips}/ (see STT_SAVE_AUDIO)")
    audio_s = sum(len(pcm) for _, pcm, _ in clips) / 32_000
    print(f"{len(clips)} clips, {audio_s:.1f} s of audio\n")

    results = []
    for spec in args.models:
        stt = build(spec)
        errors = words = 0
        times = []
        for path, pcm, reference in clips:
            started = time.perf_counter()
            text = stt.transcribe(pcm, language=args.language)
            times.append(time.perf_counter() - started)
            e, n = word_errors(reference, text)
            errors, words = errors + e, words + n
            if args.verbose or e:
                print(f"  [{spec}] {path.name}: {e} err | said {reference!r} | heard {text!r}")
        results.append((spec, errors / max(words, 1), sum(times) / len(times), max(times)))
        print()

    print(f"{'model':<22}{'WER':>8}{'avg s/clip':>13}{'max s':>9}")
    for spec, wer, avg, worst in sorted(results, key=lambda r: r[1]):
        print(f"{spec:<22}{wer:>7.1%}{avg:>13.2f}{worst:>9.2f}")


if __name__ == "__main__":
    main()
