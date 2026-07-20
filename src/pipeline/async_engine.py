import asyncio
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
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


class AsyncEngine(BaseEngine):
    def __init__(self) -> None:
        self._source: Optional[VideoSource] = None
        self._model: Optional[BaseModelProvider] = None
        self._model_id: str = ""
        self._callbacks: list[Callback] = []
        self._running = False
        self._executor = ThreadPoolExecutor(max_workers=1)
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
        self._running = True

    async def stop(self) -> None:
        self._running = False
        self._executor.shutdown(wait=True)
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
        detections = 0
        if self._task is not None and hasattr(self._task, '_last_result') and self._task._last_result:
            detections = len(self._task._last_result.detections) if self._task._last_result.detections else 0
        return EngineStats(
            fps=self._fps,
            display_fps=self._display_fps,
            latency_ms=self._latency_ms,
            frames_processed=self._frame_count,
            inference_time_ms=self._inference_time_ms,
            position_sec=self._position_sec,
            source_fps=self._fps,
            task_type=self._task.task_type if self._task is not None else "",
            detections=detections,
        )

    def _sync_task_for_model(self, mid: str):
        cfg = task_configs.get(mid, {})
        task_type = cfg.get("_task_type") or getattr(self._model, "task_type", "detect") if self._model else "detect"
        if task_type == "detect":
            task = DetectionTask(model_id=mid)
        elif task_type == "segment":
            task = SegmentationTask(model_id=mid)
        elif task_type == "pose":
            task = PoseTask(model_id=mid)
        elif task_type == "tracking":
            task = TrackingTask(model_id=mid)
        else:
            task = _PassthroughTask()
            task.task_type = task_type
        task.initialize(cfg)
        return task

    def _check_model(self):
        loaded = ModelRegistry.get_first_loaded()
        mid = loaded[0] if loaded else ""
        model = loaded[1] if loaded else None
        if mid != self._model_id:
            self._model_id = mid
            self._model = model
            if self._model is not None and mid:
                self._task = self._sync_task_for_model(mid)
            else:
                self._task = None
        return mid, model

    async def run(self) -> None:
        if self._source is None:
            return
        frame_number = 0
        loop = asyncio.get_running_loop()

        read_queue: asyncio.Queue = asyncio.Queue(maxsize=2)
        render_queue: asyncio.Queue = asyncio.Queue(maxsize=2)

        async def _capture():
            nonlocal frame_number
            seek_retries = 0
            while self._running:
                await self._pause_event.wait()
                frame = await loop.run_in_executor(self._executor, self._source.read)
                if frame is None:
                    seek_retries += 1
                    if seek_retries >= 5:
                        break
                    continue
                seek_retries = 0
                frame_number += 1
                await read_queue.put((frame_number, frame))
            await read_queue.put(None)

        async def _process():
            while True:
                item = await read_queue.get()
                if item is None:
                    await render_queue.put(None)
                    break
                seq, frame = item

                self._check_model()

                inf_timer = None
                with Timer() as frame_timer:
                    resized = resize_config.apply(frame)
                    if self._model is not None:
                        with Timer() as t:
                            result = await self._model.infer(resized)
                            if self._task is not None and result is not None:
                                result = await self._task.postprocess(resized, result)
                        inf_timer = t
                    else:
                        result = None
                elapsed_ms = frame_timer.elapsed_ms
                self._latency_ms = elapsed_ms
                self._inference_time_ms = inf_timer.elapsed_ms if inf_timer is not None else 0.0

                now = time.perf_counter()
                self._frame_times.append(now)
                cutoff = now - 1.0
                self._display_fps = sum(1 for t in self._frame_times if t > cutoff)
                self._fps = self._source.fps if self._source else 0.0

                if self._source and self._source.is_live:
                    pos = 0.0
                elif self._source:
                    pos = self._source.position_sec
                    if (pos is None or pos <= 0.0) and self._source.fps > 0:
                        pos = seq / self._source.fps
                else:
                    pos = 0.0
                self._position_sec = pos
                self._frame_count = seq

                if self._task is not None:
                    display_frame = self._task.render(resized, result)
                else:
                    display_frame = resized
                fr = FrameResult(timestamp_sec=pos, inference=result, frame_number=seq, frame=display_frame)
                await render_queue.put(fr)

        async def _emit():
            while True:
                fr = await render_queue.get()
                if fr is None:
                    break
                for cb in self._callbacks:
                    cb(fr)

        await asyncio.gather(_capture(), _process(), _emit())
