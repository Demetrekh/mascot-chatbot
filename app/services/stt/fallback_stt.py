import logging
import time

from app.services.stt.base import BatchSTT

logger = logging.getLogger(__name__)


class FallbackSTT(BatchSTT):
    """Hosted STT with a local backup: if the primary fails (network, outage, credits, timeout),
    the utterance is transcribed by the fallback instead, so the user still gets an answer.

    After a failure the primary is skipped for `cooldown_s`, so the following sentences don't
    each wait for another timeout first; then it is tried again.
    """

    serialize = False  # the primary is hosted; the fallback uses its own model lock via run()

    def __init__(self, primary: BatchSTT, fallback: BatchSTT, cooldown_s: float = 30.0) -> None:
        super().__init__(partials=None)
        self._primary = primary
        self._fallback = fallback
        self._cooldown_s = cooldown_s
        self._skip_until = 0.0

    def warm_up(self) -> None:
        try:
            self._primary.warm_up()
        except Exception:
            logger.exception("STT warm-up failed; %s", self._trip())

    def transcribe(
        self, pcm: bytes, *, fast: bool = False, prompt: str = "", language: str = ""
    ) -> str:
        # An English-only fallback would turn another language into English nonsense: then the
        # primary is the only option (no cooldown skip) and its error is passed on.
        no_fallback = self._fallback.english_only and language not in ("", "en", "auto")
        if no_fallback or time.monotonic() >= self._skip_until:
            try:
                return self._primary.run(pcm, fast=fast, prompt=prompt, language=language) or ""
            except Exception:
                if no_fallback:
                    raise
                logger.exception("STT failed; %s", self._trip())
        return self._fallback.run(pcm, fast=fast, prompt=prompt, language=language) or ""

    def _trip(self) -> str:
        """Skip the primary for the cooldown; returns the log message."""
        self._skip_until = time.monotonic() + self._cooldown_s
        return (
            f"{type(self._primary).__name__} -> {type(self._fallback).__name__} "
            f"for the next {self._cooldown_s:.0f} s"
        )
