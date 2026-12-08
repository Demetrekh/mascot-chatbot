"""Corrected-transcript tag parsing for streamed LLM replies.

The model starts each reply with `<heard>...</heard>`: the user's message as they most likely
meant it (speech recognition mishears words). `split_heard` yields one `Heard` as soon as the
tag closes, then passes the rest of the stream through (emotion tag + reply) unchanged.
Without a tag the stream passes through untouched.
"""

from collections.abc import AsyncIterator

_OPEN, _CLOSE = "<heard>", "</heard>"
_MAX_TAG_CHARS = 600  # give up waiting for </heard> after this many characters


class Heard(str):
    """The corrected user transcript."""


async def split_heard(chunks: AsyncIterator[str]) -> AsyncIterator[Heard | str]:
    buffer = ""
    decided = False

    async for chunk in chunks:
        if decided:
            yield chunk
            continue
        buffer += chunk
        s = buffer.lstrip()
        if len(s) < len(_OPEN):
            if _OPEN.startswith(s):
                continue  # could still become the tag
        elif s.startswith(_OPEN):
            if (end := s.find(_CLOSE)) != -1:
                yield Heard(s[len(_OPEN) : end].strip())
                rest = s[end + len(_CLOSE) :]
                decided = True
                if rest:
                    yield rest
                continue
            if len(s) <= _MAX_TAG_CHARS:
                continue
        decided = True  # no tag (or never closed): pass everything through
        yield buffer

    if not decided and buffer:
        yield buffer
