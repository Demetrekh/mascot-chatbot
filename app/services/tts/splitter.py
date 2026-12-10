import re
from collections.abc import AsyncIterator

# Every cut waits for the whitespace after its mark: the LLM streams parts of words, so only
# then is the mark complete ("..." streamed as "." + "..") and not inside a word or number
# ("3.5", "13,000", "Spider-Man" are never split).
# A run of sentence-end marks ("." "..." "?!").
_SENTENCE_END = re.compile(r"[.!?…]+(?=\s)")
# A clause break: , ; : or a dash. A hyphen only counts with spaces around it ("well - maybe").
_CLAUSE_BREAK = re.compile(r"(?:[,;:—–]|(?<=\s)-+)(?=\s)")
_LAST_SPACE = re.compile(r"\s+(?=\S*$)")  # start of the whitespace before the last word
_WORD = re.compile(r"\w")

# Phrase mode
_MAX_WORDS = 8
_FIRST_CHUNK_MAX_WORDS = 3
# Sentence mode
_MIN_SENTENCE_WORDS = 3  # shorter sentences ("Wait, really?") join the next one
_MAX_SENTENCE_WORDS = 25  # a longer sentence is cut at its last clause break


def has_words(text: str) -> bool:
    """False for punctuation-only text, which TTS would only turn into silence."""
    return bool(_WORD.search(text))


def _sentence_end(text: str, min_words: int) -> int | None:
    """End of the first sentence in `text` that has at least `min_words` words."""
    for match in _SENTENCE_END.finditer(text):
        if len(text[: match.end()].split()) >= min_words:
            return match.end()
    return None


def _word_boundary(text: str) -> int | None:
    """Cut point before the last word, which may still be incomplete ("super" of "superpowers").
    None if `text` is a single word."""
    match = _LAST_SPACE.search(text.rstrip())
    return match.start() if match else None


async def split_sentences(
    tokens: AsyncIterator[str], *, whole_sentences: bool = False, short_first: bool = True
) -> AsyncIterator[str]:
    """Split streamed tokens into speakable chunks, each synthesized by its own TTS request.
    Each request is intoned on its own, so every cut is audible: fewer, cleaner cuts sound better.

    Phrase mode (default): chunks end at sentence ends, clause breaks (4+ words), or ~8 words.

    Sentence mode (`whole_sentences`): chunks are whole sentences of 3+ words (a sentence over
    25 words is cut at its last clause break).

    `short_first` (phrase mode always does this): the *first* chunk is flushed early — at any
    sentence end or clause break, or after ~3 words — so TTS can start while the LLM keeps
    streaming. Only useful when the TTS is faster for shorter text (it streams).

    Length cuts never split a word. Punctuation-only text is carried into the next chunk; only
    a punctuation-only end of the reply ("!" after a length cut) is yielded on its own, so
    joining the chunks always gives the full reply text (check `has_words` before TTS).
    """
    buffer = ""
    carry = ""  # punctuation-only text held back for the next chunk
    first = True

    def sentence_mode() -> bool:
        return whole_sentences and not (first and short_first)

    def take(end: int) -> str | None:
        """Cut buffer[:end] off as a chunk; None if it has no words (kept in carry)."""
        nonlocal buffer, carry, first
        chunk, buffer = carry + buffer[:end], buffer[end:]
        if first:
            chunk = chunk.lstrip()
        if not has_words(chunk):
            carry = chunk
            return None
        carry, first = "", False
        return chunk

    async for token in tokens:
        buffer += token
        while (
            end := _sentence_end(buffer, _MIN_SENTENCE_WORDS if sentence_mode() else 0)
        ) is not None:
            if (chunk := take(end)) is not None:
                yield chunk
        if not buffer.strip():
            continue
        word_count = len(buffer.split())
        if sentence_mode():
            if word_count < _MAX_SENTENCE_WORDS:
                continue
            breaks = list(_CLAUSE_BREAK.finditer(buffer))
            end = breaks[-1].end() if breaks else _word_boundary(buffer)
        elif first:
            if match := _CLAUSE_BREAK.search(buffer):
                end = match.end()
            elif word_count >= _FIRST_CHUNK_MAX_WORDS:
                end = _word_boundary(buffer)
            else:
                continue
        elif word_count >= 4 and (match := _CLAUSE_BREAK.search(buffer)):
            end = match.end()
        elif word_count >= _MAX_WORDS:
            end = _word_boundary(buffer)
        else:
            continue
        if end is not None and (chunk := take(end)) is not None:
            yield chunk
    remainder = carry + buffer
    if first:
        remainder = remainder.lstrip()
    if remainder.strip():
        yield remainder
