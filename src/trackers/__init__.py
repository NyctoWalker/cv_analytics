from abc import ABC, abstractmethod

import numpy as np

from src.models.base import Detection


class BaseTracker(ABC):
    @abstractmethod
    def update(self, detections: list[Detection]) -> list[Detection]:
        ...

    @abstractmethod
    def reset(self) -> None:
        ...


TRACKER_REGISTRY: dict[str, type[BaseTracker]] = {}


def register_tracker(name: str):
    def wrapper(cls: type[BaseTracker]) -> type[BaseTracker]:
        TRACKER_REGISTRY[name] = cls
        return cls
    return wrapper


def create_tracker(tracker_type: str, config: dict | None = None) -> BaseTracker:
    cls = TRACKER_REGISTRY.get(tracker_type)
    if cls is None:
        raise ValueError(f"Unknown tracker type: {tracker_type}. Available: {list(TRACKER_REGISTRY)}")
    return cls(config or {})


def list_trackers() -> list[str]:
    return list(TRACKER_REGISTRY)


# Lazy import to avoid circular deps — decorators run at module load time
import src.trackers.bytetrack  # noqa: F401, E402
import src.trackers.centroid  # noqa: F401, E402
