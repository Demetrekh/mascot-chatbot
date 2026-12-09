import asyncio
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass


class TTS(ABC):
    """                                           """
    @abstractmethod
    def synthesize(self, text: str  ) -> bytes:
        pass

