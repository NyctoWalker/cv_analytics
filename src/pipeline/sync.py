import asyncio
import time
from collections import deque
from typing import Optional

from src.models.base import BaseModelProvider
from src.models.registry import ModelRegistry
from src.pipeline.base import BaseEngine, EngineStats, FrameResult, Callback
from src.server.state import resize_config, task_configs
from src.tasks.base import Task
from src.tasks.detection import DetectionTask
from src.tasks.segmentation import SegmentationTask
from src.tasks.pose import PoseTask
from src.tasks.tracking import TrackingTask
from src.utils.stats import Timer
from src.video.source import VideoSource


class _PassthroughTask(Task):
    task_type = ""
    async def postprocess(self, frame, result): return result
    def render(self, frame, result): return frame if result is not None else frame


class SyncEngine(BaseEngine):
    def __init__(self) -> None:
        self._source: Optional[VideoSource] = None
        self._model: Optional[BaseModelProvider] = None
        self._model_id: str = ""
        self._callbacks: list[Callback] = []
        self._running = False
        self._frame_count = 0
        self._fps = 0.0
        self._latency_ms = 0.0
        self._inference_time_ms = 0.0
        self._display_fps = 0.0
        self._position_sec = 0.0
        self._frame_times: deque[float] = deque(maxlen=300)
        self._task: Optional[Task] = None
        self._pause_event = asyncio.Event()
        self._pause_event.set()

    @property
    def task(self) -> Optional[Task]:
        return self._task

    @task.setter
    def task(self, value: Optional[Task]) -> None:
        self._task = value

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
            display_fps=self._display_fps,
            latency_ms=self._latency_ms,
            frames_processed=self._frame_count,
            inference_time_ms=self._inference_time_ms,
            position_sec=self._position_sec,
            source_fps=self._fps,
            task_type=self._task.task_type if self._task is not None else "",
        )

    async def run(self) -> None:
        if self._source is None:
            return
        frame_number = 0
        seek_offset = 0.0
        loop = asyncio.get_running_loop()
        while self._running:
            await self._pause_event.wait()
            loaded = ModelRegistry.get_first_loaded()
            mid = loaded[0] if loaded else ""
            self._model = loaded[1] if loaded else None
            if mid != self._model_id:
                self._model_id = mid
                if self._model is not None and mid:
                    cfg = task_configs.get(mid, {})
                    task_type = cfg.get("_task_type") or getattr(self._model, "task_type", "detect")
                    if task_type == "detect":
                        task = DetectionTask(model_id=mid)
                        task.initialize(cfg)
                        self._task = task
                    elif task_type == "segment":
                        task = SegmentationTask(model_id=mid)
                        task.initialize(cfg)
                        self._task = task
                    elif task_type == "pose":
                        task = PoseTask(model_id=mid)
                        task.initialize(cfg)
                        self._task = task
                    elif task_type == "tracking":
                        task = TrackingTask(model_id=mid)
                        task.initialize(cfg)
                        self._task = task
                    else:
                        pt = _PassthroughTask()
                        pt.task_type = task_type
                        self._task = pt
                else:
                    self._task = None

            frame = await loop.run_in_executor(None, self._source.read)
            if frame is None:
                break
            with Timer() as timer:
                resized = resize_config.apply(frame)
                if self._model is not None:
                    result = await self._model.infer(resized)
                else:
                    result = None
                if self._task is not None and result is not None:
                    result = await self._task.postprocess(resized, result)
            elapsed_ms = timer.elapsed_ms
            self._latency_ms = elapsed_ms
            self._inference_time_ms = elapsed_ms if self._model is not None else 0.0
            frame_number += 1
            self._frame_count = frame_number

            now = time.perf_counter()
            self._frame_times.append(now)
            cutoff = now - 1.0
            self._display_fps = sum(1 for t in self._frame_times if t > cutoff)

            self._fps = self._source.fps
            if self._source.is_live:
                self._position_sec = 0.0
            else:
                pos = self._source.position_sec
                if pos is not None:
                    self._position_sec = pos
                elif self._source.fps > 0:
                    self._position_sec = seek_offset + frame_number / self._source.fps

            ts = self._position_sec
            if self._task is not None:
                display_frame = self._task.render(resized, result)
            else:
                display_frame = resized
            fr = FrameResult(timestamp_sec=ts, inference=result, frame_number=frame_number, frame=display_frame)
            for cb in self._callbacks:
                cb(fr)
