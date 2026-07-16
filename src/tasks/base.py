from abc import ABC, abstractmethod
from typing import Optional

import numpy as np

from src.models.base import InferenceResult


class Task(ABC):
    task_type: str = "generic"

    def initialize(self, config: dict) -> None:
        pass

    @abstractmethod
    async def postprocess(
        self, frame: np.ndarray, result: Optional[InferenceResult]
    ) -> Optional[InferenceResult]:
        ...

    @abstractmethod
    def render(
        self, frame: np.ndarray, result: Optional[InferenceResult]
    ) -> np.ndarray:
        ...
