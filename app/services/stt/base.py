from abc import ABC, abstractmethod


class STTSession(ABC):
    """One utterance. Audio is PCM16, 16 kHz, mono."""

    @abstractmethod
    async def feed(self, chunk: bytes) -> str | None:
        """Add audio. Return the current partial transcript, or None if the provider has none."""

    @abstractmethod
    async def finish(self) -> str:
        """Speech ended: return the final transcript."""


class STT(ABC):
    """A loaded STT model. Shared across connections; each utterance gets its own session."""

    @abstractmethod
    def create_session(self) -> STTSession: ...
