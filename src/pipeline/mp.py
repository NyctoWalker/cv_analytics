import asyncio
import time
from collections import deque
from multiprocessing import Process, Queue as MPQueue
from typing import Optional

from src.pipeline.base import BaseEngine, EngineStats, FrameResult, Callback
from src.models.registry import ModelRegistry
from src.video.source import VideoSource
from src.server.state import resize_config, task_configs
from src.utils.stats import Timer


class MPEngine(BaseEngine):
    def __init__(self) -> None:
        self._source: Optional[VideoSource] = None
        self._model_id: str = ""
        self._callbacks: list[Callback] = []
        self._running = False
        self._frame_count = 0
        self._fps = 0.0
        self._latency_ms = 0.0
        self._inference_time_ms = 0.0
        self._display_fps = 0.0
        self._position_sec = 0.0
        self._source_uri: str = ""
        self._task_type: str = ""
        self._detections: int = 0
        self._worker: Optional[Process] = None
        self._result_queue: Optional[MPQueue] = None
        self._ctrl_queue: Optional[MPQueue] = None
        self._reader_task: Optional[asyncio.Task] = None
        self._arrival_times: deque[float] = deque(maxlen=300)

    async def start(self, source: VideoSource, model: Optional["BaseModelProvider"] = None, config: Optional[dict] = None) -> None:
        self._source = source
        self._source_uri = source.uri if hasattr(source, 'uri') else str(source)
        
        # Get model_id from ModelRegistry
        loaded = ModelRegistry.get_first_loaded()
        mid = loaded[0] if loaded else ""
        self._model_id = mid
        self._running = True

        # Get model path and task_type if model is loaded
        model_path = ""
        model_provider = ""
        task_type = ""
        if model is not None:
            model_path = getattr(model, 'model_path', "") or getattr(model, '_model_path', "")
            model_provider = getattr(model, 'provider_name', "") or getattr(model, '_provider_name', "ultralytics")
            task_type = model.task_type

        self._result_queue = MPQueue(maxsize=60)
        self._ctrl_queue = MPQueue()

        self._worker = Process(
            target=_mp_worker,
            args=(self._source_uri, mid, model_path, model_provider, task_type, 
                  resize_config.mode, resize_config.width, resize_config.height,
                  self._result_queue, self._ctrl_queue),
            daemon=True,
        )
        self._worker.start()

        if not source.is_live:
            pos = source.position_sec
            if pos > 0:
                self._ctrl_queue.put_nowait(("seek", pos))

        loop = asyncio.get_running_loop()
        self._reader_task = asyncio.create_task(self._read_results(loop))

    async def _read_results(self, loop: asyncio.AbstractEventLoop) -> None:
        while self._running:
            try:
                stats_dict = await loop.run_in_executor(None, self._result_queue.get)
            except Exception:
                continue
            if stats_dict is None:
                break

            seq = stats_dict["frame_number"]
            self._frame_count = seq
            self._latency_ms = stats_dict.get("latency_ms", 0.0)
            self._inference_time_ms = stats_dict.get("inference_time_ms", 0.0)
            self._position_sec = stats_dict.get("position_sec", 0.0)
            self._fps = stats_dict.get("source_fps", 0.0)
            self._task_type = stats_dict.get("task_type", "")
            self._detections = stats_dict.get("detections", 0)

            now = time.perf_counter()
            self._arrival_times.append(now)
            cutoff = now - 1.0
            self._display_fps = sum(1 for t in self._arrival_times if t > cutoff)

            frame_bytes = stats_dict.get("frame_bytes")

            fr = FrameResult(
                timestamp_sec=self._position_sec,
                inference=None,
                frame_number=seq,
                frame=None,
                encoded_jpeg=frame_bytes,
            )
            for cb in self._callbacks:
                cb(fr)

    async def stop(self) -> None:
        self._running = False
        if self._ctrl_queue is not None:
            self._ctrl_queue.put_nowait(("stop", None))
        if self._reader_task is not None:
            self._reader_task.cancel()
            try:
                await self._reader_task
            except asyncio.CancelledError:
                pass
        if self._worker is not None:
            self._worker.join(timeout=5)
            if self._worker.is_alive():
                self._worker.kill()
                self._worker.join()
            self._worker.close()
        if self._source is not None:
            self._source.release()
        self._source = None
        self._worker = None

    async def pause(self) -> None:
        if self._ctrl_queue is not None:
            self._ctrl_queue.put_nowait(("pause", None))

    async def resume(self) -> None:
        if self._ctrl_queue is not None:
            self._ctrl_queue.put_nowait(("resume", None))

    async def seek(self, timestamp_sec: float) -> None:
        if self._source is not None:
            self._source.seek(timestamp_sec)
        if self._ctrl_queue is not None:
            self._ctrl_queue.put_nowait(("seek", timestamp_sec))

    def subscribe(self, callback: Callback) -> None:
        self._callbacks.append(callback)

    def unsubscribe(self, callback: Callback) -> None:
        self._callbacks.remove(callback)

    async def run(self) -> None:
        while self._running:
            await asyncio.sleep(0.1)

    def stats(self) -> EngineStats:
        return EngineStats(
            fps=self._fps,
            display_fps=self._display_fps,
            latency_ms=self._latency_ms,
            frames_processed=self._frame_count,
            inference_time_ms=self._inference_time_ms,
            position_sec=self._position_sec,
            source_fps=self._fps,
            task_type=self._task_type,
            detections=self._detections,
        )


def _mp_worker(source_uri, model_id, model_path, model_provider, task_type,
                resize_mode, resize_w, resize_h,
                result_queue, ctrl_queue):
    import sys
    try:
        _mp_worker_impl(source_uri, model_id, model_path, model_provider, task_type,
                        resize_mode, resize_w, resize_h,
                        result_queue, ctrl_queue)
    except Exception:
        import traceback
        traceback.print_exc()
        sys.stdout.flush()
    finally:
        try:
            result_queue.put(None)
        except Exception:
            pass


def _mp_worker_impl(source_uri, model_id, model_path, model_provider, task_type,
                     resize_mode, resize_w, resize_h,
                     result_queue, ctrl_queue):
    import sys
    from pathlib import Path
    _root = Path(__file__).resolve().parent.parent.parent
    if str(_root) not in sys.path:
        sys.path.insert(0, str(_root))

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

    import cv2
    from src.models.ultralytics import UltralyticsYOLO
    from src.server.state import task_configs
    from src.tasks.detection import DetectionTask
    from src.tasks.segmentation import SegmentationTask
    from src.tasks.pose import PoseTask
    from src.tasks.tracking import TrackingTask
    from src.utils.resize import ResizeConfig
    from src.video.source import VideoSource

    class _PassthroughTask:
        task_type = ""
        def postprocess(self, frame, result): return result
        def render(self, frame, result): return frame if result is not None else frame

    source = VideoSource(source_uri)
    source.open()

    resize_cfg = ResizeConfig()
    resize_cfg.mode = resize_mode
    resize_cfg.width = resize_w
    resize_cfg.height = resize_h

    # Load model in worker process
    model = None
    task = None
    if model_path and model_provider == "ultralytics":
        provider = UltralyticsYOLO()
        loop.run_until_complete(provider.load(model_path))
        model = provider
        # Use passed task_type or model's task_type
        actual_task_type = task_type or model.task_type
        cfg = task_configs.get(model_id, {})
        if actual_task_type == "detect":
            task = DetectionTask(model_id=model_id)
        elif actual_task_type == "segment":
            task = SegmentationTask(model_id=model_id)
        elif actual_task_type == "pose":
            task = PoseTask(model_id=model_id)
        elif actual_task_type == "tracking":
            task = TrackingTask(model_id=model_id)
        else:
            task = _PassthroughTask()
            task.task_type = actual_task_type
        task.initialize(cfg)
    else:
        pass

    running = True
    paused = False
    frame_number = 0
    seek_offset = 0.0

    while running:
        try:
            cmd, val = ctrl_queue.get_nowait()
        except Exception:
            pass
        else:
            if cmd == "stop":
                running = False
                break
            elif cmd == "pause":
                paused = True
            elif cmd == "resume":
                paused = False
            elif cmd == "seek":
                source.seek(val)
                seek_offset = val

        if paused:
            try:
                cmd, val = ctrl_queue.get(timeout=0.1)
                if cmd == "resume":
                    paused = False
                elif cmd == "stop":
                    running = False
                    break
            except Exception:
                continue

        frame = source.read()
        if frame is None:
            break

        frame_number += 1

        with Timer() as timer:
            resized = resize_cfg.apply(frame)
            if model is not None:
                result = loop.run_until_complete(_run_inference(model, task, resized))
            else:
                result = None
        elapsed_ms = timer.elapsed_ms

        if source.is_live:
            pos = 0.0
        else:
            pos = source.position_sec
            if pos is None and source.fps > 0:
                pos = seek_offset + frame_number / source.fps

        if task is not None:
            display = task.render(resized, result)
        else:
            display = resized

        detection_count = len(result.detections) if result and result.detections else 0

        ret, buf = cv2.imencode(".jpg", display, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if ret:
            try:
                result_queue.put({
                    "frame_number": frame_number,
                    "frame_bytes": buf.tobytes(),
                    "frame_h": display.shape[0],
                    "frame_w": display.shape[1],
                    "frame_c": display.shape[2],
                    "latency_ms": elapsed_ms,
                    "inference_time_ms": elapsed_ms if model is not None else 0.0,
                    "position_sec": pos,
                    "source_fps": source.fps,
                    "task_type": task.task_type if task is not None else "",
                    "detections": detection_count,
                })
            except Exception:
                pass

    source.release()
    result_queue.put(None)
