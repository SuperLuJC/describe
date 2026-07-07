from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional


class BaseLVLMClient(ABC):
    @abstractmethod
    def describe(self, image_path: str, prompt: str,
                 system_prompt: Optional[str] = None) -> str:
        ...

    @abstractmethod
    def validate_connection(self) -> bool:
        ...
