"""Emotion tag parsing for streamed LLM replies.

The model starts each reply with `<emotion>X</emotion>`. `split_emotion` turns a stream of text
chunks into: exactly one `Emotion` first, then the remaining text chunks, without waiting for
the whole reply.
"""

import re
from collections.abc import AsyncIterator
from enum import StrEnum


class Emotion(StrEnum):
    # Placeholder set; must match the Rive state machine inputs once the avatar is designed.
    NEUTRAL = "neutral"
    HAPPY = "happy"
    SAD = "sad"
    SURPRISED = "surprised"
    ANGRY = "angry"
    THINKING = "thinking"


_OPEN = "<emotion>"
# The closing tag is matched loosely: models sometimes write a broken one ("</em>").
_TAG = re.compile(r"\s*<emotion>\s*([A-Za-z_]+)\s*</[^>]*>")
_ANY_CLOSE = re.compile(r"</[^>]*>")  # a complete closing tag of any spelling
_MAX_TAG_CHARS = 40  # give up waiting for a tag after this many characters


def _parse(value: str) -> Emotion:
    try:
        return Emotion(value.lower())
    except ValueError:
        return Emotion.NEUTRAL


def _could_still_be_tag(buffer: str) -> bool:
    s = buffer.lstrip()
    if len(s) > _MAX_TAG_CHARS:
        return False
    if len(s) < len(_OPEN):
        return _OPEN.startswith(s)
    return s.startswith(_OPEN) and not _ANY_CLOSE.search(s)


async def split_emotion(chunks: AsyncIterator[str]) -> AsyncIterator[Emotion | str]:
    """Yield one Emotion (NEUTRAL if the tag is missing or invalid), then the text chunks."""
    buffer = ""
    decided = False
    leading = True  # strip whitespace between the tag and the first words

    async for chunk in chunks:
        if not decided:
            buffer += chunk
            if match := _TAG.match(buffer):
                yield _parse(match.group(1))
                chunk, decided = buffer[match.end() :], True
            elif not _could_still_be_tag(buffer):
                yield Emotion.NEUTRAL
                chunk, decided = buffer, True
            else:
                continue
        if leading:
            chunk = chunk.lstrip()
            leading = not chunk
        if chunk:
            yield chunk

    if not decided:  # stream ended while still looking like the start of a tag
        yield Emotion.NEUTRAL
