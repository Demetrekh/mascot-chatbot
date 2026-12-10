"""Check the speaker lock's voiceprints on your own recordings (no server, no network after
the model download, nothing sent anywhere).

Your clips in recordings/ (STT_SAVE_AUDIO) are mostly your own voice, so they should score
high against each other. Typical for this model: same person ~0.5-0.8, different people
~0.0-0.3. If your clips score low against each other, the voiceprints themselves are off.

Run:  uv run python scripts/speaker_scores.py
      --clips <folder>   your clips (default: recordings)
      --other <folder>   optional: clips of someone else, to see the gap between voices
      --raw              don't cut silence/noise first (compare with and without)
      --limit N          clips per folder (default 40, spread over the folder)
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run from anywhere

from app.config import settings
from app.services.speaker import SherpaEncoder
from app.services.speaker.speech import speech_only
from app.services.stt.recordings import load_clips

BYTES_PER_MS = 32
MIN_SPEECH_MS = 500


def voiceprints(encoder, folder: str, limit: int, raw: bool) -> list[tuple[str, np.ndarray]]:
    clips = load_clips(folder)
    if not clips:
        raise SystemExit(f"no .wav + .txt pairs in {folder}/ (see STT_SAVE_AUDIO)")
    step = max(1, len(clips) // limit)
    result = []
    for path, pcm, _ in clips[::step][:limit]:
        audio = pcm if raw else speech_only(pcm)
        if len(audio) // BYTES_PER_MS < MIN_SPEECH_MS:
            continue  # too little speech to judge (the lock lets these through)
        result.append((path.name, encoder.embed(audio)))
    print(f"{folder}: {len(result)} clips with >= {MIN_SPEECH_MS} ms of speech")
    return result


def describe(name: str, scores: np.ndarray) -> None:
    p10, median, p90 = np.percentile(scores, [10, 50, 90])
    print(f"  {name:<28} median {median:5.2f}   10%: {p10:5.2f}   90%: {p90:5.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--clips", default=settings.stt.save_audio_dir)
    parser.add_argument("--other", default="")
    parser.add_argument("--raw", action="store_true")
    parser.add_argument("--limit", type=int, default=40)
    args = parser.parse_args()

    encoder = SherpaEncoder(settings.speaker)
    mine = voiceprints(encoder, args.clips, args.limit, args.raw)
    if len(mine) < 2:
        raise SystemExit("need at least 2 clips with speech")

    # Sanity check: the same clip, shifted by 0.2 s, must look like the same voice.
    _, first_pcm, _ = load_clips(args.clips)[0]
    first = first_pcm if args.raw else speech_only(first_pcm)
    shifted = encoder.embed(first[6400:]) if len(first) > 6400 + 16000 else None
    if shifted is not None:
        self_score = float(np.dot(encoder.embed(first), shifted))
        verdict = "OK" if self_score >= 0.8 else "SUSPICIOUS: features may be wrong"
        print(f"\nsame clip, shifted 0.2 s: {self_score:.2f}  ({verdict})")

    vectors = np.stack([v for _, v in mine])
    matrix = vectors @ vectors.T
    pairs = matrix[np.triu_indices(len(mine), k=1)]
    print("\nsimilarity")
    describe("your clips vs each other", pairs)

    if args.other:
        others = voiceprints(encoder, args.other, args.limit, args.raw)
        if others:
            cross = vectors @ np.stack([v for _, v in others]).T
            describe("your clips vs other voice", cross.ravel())

    # Clips least like the rest: maybe another person, noise, or a very short word.
    average = (matrix.sum(axis=1) - 1) / (len(mine) - 1)
    print("\nleast like the others (another voice? noise?):")
    for index in np.argsort(average)[:5]:
        print(f"  {average[index]:5.2f}  {mine[index][0]}")

    median = float(np.median(pairs))
    print()
    if median >= 0.5:
        print(f"Voiceprints look fine (median {median:.2f}). Problems are enrollment/threshold.")
    elif median >= 0.35:
        print(f"Borderline (median {median:.2f}): noisy audio, or try SPEAKER_THRESHOLD ~0.3.")
    else:
        print(f"Too low for one voice (median {median:.2f}): the features are likely wrong.")


if __name__ == "__main__":
    main()
