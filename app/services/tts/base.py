from abc import ABC, abstractmethod
from collections.abc import AsyncIterator


class TTS(ABC):
    # How the reply is split into requests (see splitter.py). Each request is intoned on its own,
    # so fewer, longer chunks sound smoother.
    whole_sentences: bool = False  # chunks are whole sentences, not short phrases
    short_first: bool = True  # ...except a short first chunk: only helps if shorter text is faster
    max_parallel: int = 4  # TTS requests in flight per reply

    async def warm_up(self) -> None:
        """A client connected: prepare for its first reply (e.g. open a connection)."""

    @abstractmethod
    def synthesize_stream(self, text: str) -> AsyncIterator[bytes]:
        pass
