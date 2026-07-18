from typing import Optional

from src.pipeline.base import BaseEngine, EngineType
from src.pipeline.async_engine import AsyncEngine
from src.pipeline.threaded import ThreadEngine
from src.pipeline.mp import MPEngine
from src.video.source import VideoSource


_ENGINE_MAP = {
    EngineType.SYNC: AsyncEngine,
    EngineType.ASYNC: AsyncEngine,
    EngineType.THREADED: ThreadEngine,
    EngineType.MP: MPEngine,
}


def create_engine(engine_type: str, source: Optional[VideoSource] = None) -> BaseEngine:
    et = EngineType(engine_type)
    cls = _ENGINE_MAP.get(et)
    if cls is None:
        raise ValueError(f"Unknown engine type: {engine_type}")
    return cls()
