from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class Detection:
    class_id: int
    class_name: str
    confidence: float
    bbox: tuple[float, float, float, float]


@dataclass
class InferenceResult:
    detections: list[Detection] = field(default_factory=list)
    masks: Optional[list[np.ndarray]] = None
    keypoints: Optional[list[list[tuple[float, float, float]]]] = None
    frame: Optional[np.ndarray] = None


class BaseModelProvider(ABC):
    @abstractmethod
    async def load(self, model_path: str, device: str = "auto") -> None: ...

    @abstractmethod
    async def infer(self, frame: np.ndarray) -> Optional[InferenceResult]: ...

    @abstractmethod
    async def unload(self) -> None: ...

    @property
    @abstractmethod
    def config_schema(self) -> dict: ...

    @property
    def task_type(self) -> str:
        return "detect"

    @property
    def class_names(self) -> list[str]:
        return []
