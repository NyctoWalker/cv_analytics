import asyncio
from typing import Optional

from src.models.base import BaseModelProvider
from src.pipeline.base import BaseEngine, EngineStats, FrameResult, Callback
from src.server.state import resize_config
from src.utils.stats import Timer
from src.video.source import VideoSource


class SyncEngine(BaseEngine):
    def __init__(self) -> None:
        self._source: Optional[VideoSource] = None
        self._model: Optional[BaseModelProvider] = None
        self._callbacks: list[Callback] = []
        self._running = False
        self._frame_count = 0
        self._fps = 0.0
        self._latency_ms = 0.0
        self._inference_time_ms = 0.0
        self._pause_event = asyncio.Event()
        self._pause_event.set()

    async def start(self, source: VideoSource, model: BaseModelProvider, config: Optional[dict] = None) -> None:
        self._source = source
        self._model = model
        source.open()
        self._running = True

    async def stop(self) -> None:
        self._running = False
        if self._source is not None:
            self._source.release()
        self._source = None
        self._model = None

    async def pause(self) -> None:
        self._pause_event.clear()

    async def resume(self) -> None:
        self._pause_event.set()

    async def seek(self, timestamp_sec: float) -> None:
        if self._source is not None:
            self._source.seek(timestamp_sec)

    def subscribe(self, callback: Callback) -> None:
        self._callbacks.append(callback)

    def unsubscribe(self, callback: Callback) -> None:
        self._callbacks.remove(callback)

    def stats(self) -> EngineStats:
        return EngineStats(
            fps=self._fps,
            latency_ms=self._latency_ms,
            frames_processed=self._frame_count,
            inference_time_ms=self._inference_time_ms,
        )

    async def run(self) -> None:
        if self._source is None or self._model is None:
            return
        frame_number = 0
        loop = asyncio.get_running_loop()
        while self._running:
            await self._pause_event.wait()
            frame = await loop.run_in_executor(None, self._source.read)
            if frame is None:
                break
            with Timer() as timer:
                resized = resize_config.apply(frame)
                result = await self._model.infer(resized)
            self._latency_ms = timer.elapsed_ms
            self._inference_time_ms = timer.elapsed_ms
            frame_number += 1
            self._frame_count = frame_number
            ts = frame_number / self._source.fps if self._source.fps > 0 else 0.0
            fr = FrameResult(timestamp_sec=ts, inference=result, frame_number=frame_number)
            for cb in self._callbacks:
                cb(fr)
