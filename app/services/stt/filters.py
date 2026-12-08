"""Drop transcripts that are almost certainly not real user speech.

Whisper-style models "hallucinate" stock phrases from their training data (YouTube subtitles)
when given noise or silence. These reach the LLM as if the user said them. Provider-agnostic:
applied in /talk to every final transcript.
"""

import re

# Normalized (lowercase, punctuation -> space, single spaces). Keep this list to phrases that are
# very unlikely to be a whole real utterance to a mascot.
HALLUCINATIONS = frozenset(
    {
        "you",
        "thank you",
        "thank you very much",
        "thanks for watching",
        "thank you for watching",
        "thanks for watching and see you next time",
        "please subscribe",
        "like and subscribe",
        "subscribe to my channel",
        "subtitles by the amara org community",
        "transcription by castingwords",
        "bye",
        "bye bye",
        "the end",
    }
)


def normalize(text: str) -> str:
    # Punctuation becomes a space, so "Bye-bye." -> "bye bye" (removing it gave "byebye").
    text = re.sub(r"[^\w\s]", " ", text.lower())
    return " ".join(text.split())


def is_noise_transcript(text: str) -> bool:
    """True for empty text, text without letters, or a known hallucination phrase."""
    norm = normalize(text)
    if not any(ch.isalpha() for ch in norm):
        return True
    return norm in HALLUCINATIONS
