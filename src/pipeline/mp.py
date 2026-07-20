import asyncio
import logging
import time
from collections import deque
from multiprocessing import Process, Queue as MPQueue
from typing import Optional

from src.pipeline.base import BaseEngine, EngineStats, FrameResult, Callback
from src.models.registry import ModelRegistry
from src.video.source import VideoSource
from src.server.state import resize_config, task_configs as server_task_configs
from src.utils.stats import Timer

logger = logging.getLogger(__name__)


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
        self._worker_ready: bool = False
        self._last_loaded_mid: str = ""

    async def start(self, source: VideoSource, model: Optional["BaseModelProvider"] = None, config: Optional[dict] = None) -> None:
        self._source = source
        self._source_uri = source.uri if hasattr(source, 'uri') else str(source)

        loaded = ModelRegistry.get_first_loaded()
        mid = loaded[0] if loaded else ""
        self._model_id = mid
        self._last_loaded_mid = mid
        self._running = True
        self._worker_ready = False

        model_path = ""
        model_provider = ""
        task_type = ""
        if model is not None:
            model_path = getattr(model, 'model_path', "") or getattr(model, '_model_path', "")
            model_provider = getattr(model, 'provider_name', "") or getattr(model, '_provider_name', "ultralytics")
            task_type = model.task_type

        self._result_queue = MPQueue(maxsize=60)
        self._ctrl_queue = MPQueue()

        import json
        serialized_task_configs = json.dumps(server_task_configs)

        self._worker = Process(
            target=_mp_worker,
            args=(self._source_uri, mid, model_path, model_provider, task_type,
                  resize_config.mode, resize_config.width, resize_config.height,
                  self._result_queue, self._ctrl_queue,
                  serialized_task_configs, "cpu"),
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
                msg = await loop.run_in_executor(None, self._result_queue.get)
            except Exception:
                await asyncio.sleep(0.01)
                continue
            if msg is None:
                break

            if isinstance(msg, dict) and msg.get("type") == "error":
                logger.error("MP worker error: %s", msg.get("message", ""))
                continue
            if isinstance(msg, dict) and msg.get("type") == "ready":
                self._worker_ready = True
                continue

            stats_dict = msg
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
        logger.info("MP worker result reader finished")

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
            self._worker.join(timeout=3)
            if self._worker.is_alive():
                logger.warning("MP worker still alive — killing")
                self._worker.kill()
                self._worker.join()
            self._worker.close()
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

    async def _check_model(self) -> None:
        loaded = ModelRegistry.get_first_loaded()
        mid = loaded[0] if loaded else ""
        if mid != self._last_loaded_mid:
            self._last_loaded_mid = mid
            self._model_id = mid
            if mid and loaded and loaded[1] is not None:
                model = loaded[1]
                model_path = getattr(model, 'model_path', "") or getattr(model, '_model_path', "")
                model_provider = getattr(model, 'provider_name', "") or getattr(model, '_provider_name', "ultralytics")
                task_type = model.task_type
                import json
                cfg_json = json.dumps(server_task_configs.get(mid, {}))
                self._ctrl_queue.put_nowait(("load_model", mid, model_path, model_provider, task_type, cfg_json))
                logger.info("Sent load_model to worker: %s (%s)", mid, task_type)
            else:
                self._ctrl_queue.put_nowait(("unload_model",))
                logger.info("Sent unload_model to worker")

    async def run(self) -> None:
        while self._running:
            await self._check_model()
            await asyncio.sleep(0.5)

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
                result_queue, ctrl_queue,
                task_configs_json="{}", device="cpu"):
    import sys
    try:
        _mp_worker_impl(source_uri, model_id, model_path, model_provider, task_type,
                        resize_mode, resize_w, resize_h,
                        result_queue, ctrl_queue,
                        task_configs_json, device)
    except Exception:
        import traceback
        tb = traceback.format_exc()
        try:
            result_queue.put({"type": "error", "message": tb})
        except Exception:
            pass
        sys.stderr.write(f"MP worker fatal error:\n{tb}\n")
        sys.stderr.flush()
    finally:
        try:
            result_queue.put(None)
        except Exception:
            pass


def _mp_worker_impl(source_uri, model_id, model_path, model_provider, task_type,
                     resize_mode, resize_w, resize_h,
                     result_queue, ctrl_queue,
                     task_configs_json="{}", device="cpu"):
    import json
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
    from src.tasks.detection import DetectionTask
    from src.tasks.segmentation import SegmentationTask
    from src.tasks.pose import PoseTask
    from src.tasks.tracking import TrackingTask
    from src.utils.resize import ResizeConfig
    from src.video.source import VideoSource

    task_cfg = json.loads(task_configs_json) if task_configs_json else {}

    class _PassthroughTask:
        task_type = ""
        def postprocess(self, frame, result): return result
        def render(self, frame, result): return frame if result is not None else frame

    def _load_model(mid: str, model_path_str: str, provider_name: str, tt: str, cfg_json: str):
        nonlocal model, task
        if model is not None:
            _unload_model()
        if provider_name == "ultralytics" and model_path_str:
            provider = UltralyticsYOLO()
            loop.run_until_complete(provider.load(model_path_str, device=device))
            model = provider
            cfg = json.loads(cfg_json) if cfg_json else {}
            actual_task_type = cfg.get("_task_type") or tt or model.task_type
            if actual_task_type == "detect":
                task = DetectionTask(model_id=mid)
            elif actual_task_type == "segment":
                task = SegmentationTask(model_id=mid)
            elif actual_task_type == "pose":
                task = PoseTask(model_id=mid)
            elif actual_task_type == "tracking":
                task = TrackingTask(model_id=mid)
            else:
                task = _PassthroughTask()
                task.task_type = actual_task_type
            task.initialize(cfg)

    def _unload_model():
        nonlocal model, task
        model = None
        task = None

    source = VideoSource(source_uri)
    source.open()

    resize_cfg = ResizeConfig()
    resize_cfg.mode = resize_mode
    resize_cfg.width = resize_w
    resize_cfg.height = resize_h

    model = None
    task = None
    if model_path and model_provider == "ultralytics":
        _load_model(model_id, model_path, model_provider, task_type, json.dumps(task_cfg.get(model_id, {})))

    try:
        result_queue.put({"type": "ready", "model_loaded": model is not None})
    except Exception:
        pass

    running = True
    paused = False
    frame_number = 0
    seek_offset = 0.0

    while running:
        try:
            cmd, *val = ctrl_queue.get_nowait()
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
                source.seek(val[0])
                seek_offset = val[0]
            elif cmd == "load_model":
                _load_model(*val)
            elif cmd == "unload_model":
                _unload_model()

        if paused:
            try:
                cmd, *val = ctrl_queue.get(timeout=0.1)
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

        inf_timer = None
        with Timer() as frame_timer:
            resized = resize_cfg.apply(frame)
            if model is not None:
                with Timer() as t:
                    result = loop.run_until_complete(_run_inference(model, task, resized))
                inf_timer = t
            else:
                result = None
            if task is not None:
                display = task.render(resized, result)
            else:
                display = resized
            ret, buf = cv2.imencode(".jpg", display, [cv2.IMWRITE_JPEG_QUALITY, 85])
        elapsed_ms = frame_timer.elapsed_ms
        inference_ms = inf_timer.elapsed_ms if model is not None else 0.0

        detection_count = len(result.detections) if result and result.detections else 0

        if source.is_live:
            pos = 0.0
        else:
            pos = source.position_sec
            if pos is None and source.fps > 0:
                pos = seek_offset + frame_number / source.fps
        if ret:
            for attempt in range(3):
                try:
                    result_queue.put({
                        "frame_number": frame_number,
                        "frame_bytes": buf.tobytes(),
                        "frame_h": display.shape[0],
                        "frame_w": display.shape[1],
                        "frame_c": display.shape[2],
                        "latency_ms": elapsed_ms,
                        "inference_time_ms": inference_ms,
                        "position_sec": pos,
                        "source_fps": source.fps,
                        "task_type": task.task_type if task is not None else "",
                        "detections": detection_count,
                    }, timeout=1.0)
                    break
                except Exception:
                    try:
                        peek = ctrl_queue.get_nowait()
                        if isinstance(peek, (list, tuple)) and peek[0] == "stop":
                            running = False
                            break
                    except Exception:
                        pass
            if not running:
                break

    source.release()
    result_queue.put(None)
