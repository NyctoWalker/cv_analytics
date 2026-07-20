import asyncio
import time
from collections import deque
from queue import Queue as ThreadQueue, Empty as QueueEmpty
from threading import Event, Thread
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


class ThreadEngine(BaseEngine):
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
        self._task: Optional[Task] = None
        self._capture_thread: Optional[Thread] = None
        self._process_thread: Optional[Thread] = None
        self._drain_task: Optional[asyncio.Task] = None
        self._drain_queue: Optional[ThreadQueue] = None
        self._pause_event = Event()
        self._pause_event.set()
        self._raw_queue: Optional[ThreadQueue] = None
        self._frame_times: deque[float] = deque(maxlen=300)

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

    async def start(self, source: VideoSource, model: BaseModelProvider, config: Optional[dict] = None) -> None:
        self._source = source
        self._model = model
        self._running = True
        self._check_model()

        self._raw_queue = ThreadQueue(maxsize=30)
        self._drain_queue = ThreadQueue(maxsize=5)
        self._capture_thread = Thread(target=self._capture_loop, daemon=True)
        self._process_thread = Thread(target=self._process_loop, daemon=True)
        self._capture_thread.start()
        self._process_thread.start()
        self._drain_task = asyncio.create_task(self._drain_loop())

    async def stop(self) -> None:
        self._running = False
        self._pause_event.set()
        if self._raw_queue is not None:
            drained = 0
            while drained < self._raw_queue.qsize() + 1:
                try:
                    self._raw_queue.get_nowait()
                    drained += 1
                except Exception:
                    break
        if self._drain_queue is not None:
            try:
                self._drain_queue.put(None, block=False)
            except Exception:
                pass
        if self._drain_task is not None:
            self._drain_task.cancel()
            try:
                await self._drain_task
            except asyncio.CancelledError:
                pass
            self._drain_task = None
        if self._capture_thread and self._capture_thread.is_alive():
            self._capture_thread.join(timeout=3)
        if self._process_thread and self._process_thread.is_alive():
            self._process_thread.join(timeout=3)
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

    async def run(self) -> None:
        while self._running:
            await asyncio.sleep(0.1)

    def stats(self) -> EngineStats:
        detections = len(self._task.inference.detections) if hasattr(self, '_task') and self._task and hasattr(self._task, 'inference') and self._task.inference and self._task.inference.detections else 0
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

    async def _drain_loop(self) -> None:
        loop = asyncio.get_running_loop()
        while self._running:
            try:
                fr = await loop.run_in_executor(None, self._drain_queue.get)
            except Exception:
                continue
            if fr is None:
                break
            for cb in self._callbacks:
                cb(fr)

    def _capture_loop(self):
        frame_number = 0
        seek_retries = 0
        while self._running:
            self._pause_event.wait()
            frame = self._source.read()
            if frame is None:
                seek_retries += 1
                if seek_retries >= 5:
                    break
                continue
            seek_retries = 0
            frame_number += 1
            self._raw_queue.put((frame_number, frame))

    def _process_loop(self):
        import asyncio
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

        async def _run_inference(model, task, resized):
            if model is None:
                return None
            result = await model.infer(resized)
            if task is not None and result is not None:
                result = await task.postprocess(resized, result)
            return result

        seek_offset = 0.0
        while self._running:
            try:
                item = self._raw_queue.get(timeout=0.5)
            except QueueEmpty:
                continue
            if item is None:
                break
            seq, frame = item

            self._check_model()

            inf_timer = None
            with Timer() as frame_timer:
                resized = resize_config.apply(frame)
                if self._model is not None:
                    with Timer() as t:
                        result = loop.run_until_complete(_run_inference(self._model, self._task, resized))
                    inf_timer = t
                else:
                    result = None
            elapsed_ms = frame_timer.elapsed_ms
            inference_ms = inf_timer.elapsed_ms if inf_timer is not None else 0.0

            now = time.perf_counter()
            self._frame_times.append(now)
            cutoff = now - 1.0
            display_fps = sum(1 for t in self._frame_times if t > cutoff)

            if self._source:
                if self._source.is_live:
                    pos = 0.0
                else:
                    pos = self._source.position_sec
                    if pos is None and self._source.fps > 0:
                        pos = seek_offset + seq / self._source.fps
            else:
                pos = 0.0

            if self._task is not None:
                display_frame = self._task.render(resized, result)
            else:
                display_frame = resized

            fr = FrameResult(timestamp_sec=pos, inference=result, frame_number=seq, frame=display_frame)

            self._latency_ms = elapsed_ms
            self._inference_time_ms = inference_ms
            self._display_fps = display_fps
            self._fps = self._source.fps if self._source else 0.0
            self._position_sec = pos
            self._frame_count = seq

            if self._drain_queue is not None:
                self._drain_queue.put(fr)

    def _notify_callbacks(self, fr: FrameResult):
        for cb in self._callbacks:
            cb(fr)
