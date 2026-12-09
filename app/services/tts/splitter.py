from collections.abc import AsyncIterator
import re


_SENTENCE_END = re.compile(r"[.!?]")


async def split_sentences(tokens: AsyncIterator[str]) -> AsyncIterator[str]:
    buffer = ""
    async for token in tokens:
        buffer += token
        while match := _SENTENCE_END.search(buffer):
            pos = match.start()
            sentence = buffer[: pos + 1].strip()
            buffer = buffer[pos + 1:]
            if sentence:
                yield sentence
    remainder = buffer.strip()
    if remainder:
        yield remainder