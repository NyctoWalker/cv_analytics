from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from src.models.base import BaseModelProvider, InferenceResult
from src.video.source import VideoSource


@dataclass
class EngineStats:
    fps: float = 0.0
    display_fps: float = 0.0
    latency_ms: float = 0.0
    frames_processed: int = 0
    inference_time_ms: float = 0.0
    position_sec: float = 0.0
    source_fps: float = 0.0
    task_type: str = ""


@dataclass
class FrameResult:
    timestamp_sec: float
    inference: Optional[InferenceResult]
    frame_number: int
    frame: Optional[np.ndarray] = None


Callback = Callable[[FrameResult], None]


class BaseEngine(ABC):
    @abstractmethod
    async def start(self, source: VideoSource, model: BaseModelProvider, config: Optional[dict] = None) -> None: ...

    @abstractmethod
    async def stop(self) -> None: ...

    @abstractmethod
    async def pause(self) -> None: ...

    @abstractmethod
    async def resume(self) -> None: ...

    @abstractmethod
    async def seek(self, timestamp_sec: float) -> None: ...

    @abstractmethod
    def subscribe(self, callback: Callback) -> None: ...

    @abstractmethod
    def unsubscribe(self, callback: Callback) -> None: ...

    @abstractmethod
    def stats(self) -> EngineStats: ...
