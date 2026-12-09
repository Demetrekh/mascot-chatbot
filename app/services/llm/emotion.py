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


# Tags that must never reach the screen or TTS: models sometimes repeat the emotion tag (or the
# heard tag) inside the reply text.
_STRAY_PAIR = re.compile(
    r"<emotion>[^<]{0,30}</[^>]*>|<heard>.*?</heard>", re.DOTALL | re.IGNORECASE
)
_STRAY_SINGLE = re.compile(r"</?(?:emotion|heard)\b[^>]*>", re.IGNORECASE)
_TAG_STARTS = ("<emotion", "<heard", "</emotion", "</heard")
_MAX_HELD = {"<emotion": _MAX_TAG_CHARS, "<heard": 600}


def _maybe_tag(s: str) -> bool:
    """`s` starts with "<": could it still become a stray tag once more text arrives?"""
    low = s.lower()
    if any(start.startswith(low) for start in _TAG_STARTS):  # e.g. "<emo"
        return True
    for opener, limit in _MAX_HELD.items():
        if low.startswith(opener):
            return len(s) <= limit and not _ANY_CLOSE.search(low[1:])
    return False


def _drain(buffer: str, final: bool) -> tuple[str, str]:
    """Split `buffer` into (text safe to emit with stray tags removed, text to hold back)."""
    out = []
    while (i := buffer.find("<")) != -1:
        out.append(buffer[:i])
        buffer = buffer[i:]
        if match := _STRAY_PAIR.match(buffer):
            buffer = buffer[match.end() :]
        elif not final and _maybe_tag(buffer):
            return "".join(out), buffer  # wait for more text
        elif match := _STRAY_SINGLE.match(buffer):
            buffer = buffer[match.end() :]
        else:
            out.append("<")  # an ordinary "<" ("3 < 5")
            buffer = buffer[1:]
    out.append(buffer)
    return "".join(out), ""


async def strip_stray_tags(items: AsyncIterator[Emotion | str]) -> AsyncIterator[Emotion | str]:
    """Pass Emotions through; remove stray <emotion>/<heard> tags from the text chunks (also when
    a tag is split across chunks)."""
    buffer = ""
    leading = True  # drop whitespace left at the start by a removed tag

    async for item in items:
        if isinstance(item, Emotion):
            yield item
            continue
        text, buffer = _drain(buffer + item, final=False)
        if leading:
            text = text.lstrip()
            leading = not text
        if text:
            yield text

    text, _ = _drain(buffer, final=True)
    if leading:
        text = text.lstrip()
    if text:
        yield text
