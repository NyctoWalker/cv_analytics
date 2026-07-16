import asyncio
import time
from collections import deque
from typing import Optional

import cv2
import numpy as np
from fastapi import APIRouter, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from src.models.registry import ModelRegistry
from src.pipeline.sync import SyncEngine
from src.server.state import resize_config as server_resize_config
from src.utils.resize import ResizeConfig

router = APIRouter()

stream_stats: dict[str, dict] = {}


class SourceInfo(BaseModel):
    uri: str
    is_live: bool
    fps: float
    frame_count: int
    duration_sec: float
    width: int
    height: int


class HealthResponse(BaseModel):
    status: str
    version: str


@router.get("/api/health", response_model=HealthResponse)
async def health():
    return HealthResponse(status="ok", version="0.1.0")


class StreamConfigResponse(BaseModel):
    resize_mode: str
    resize_w: int
    resize_h: int


class StreamConfigRequest(BaseModel):
    resize_mode: str = "off"
    resize_w: int = 0
    resize_h: int = 0


@router.get("/api/stream/config", response_model=StreamConfigResponse)
async def get_stream_config():
    return StreamConfigResponse(
        resize_mode=server_resize_config.mode,
        resize_w=server_resize_config.width,
        resize_h=server_resize_config.height,
    )


@router.post("/api/stream/config", response_model=StreamConfigResponse)
async def set_stream_config(body: StreamConfigRequest):
    server_resize_config.mode = body.resize_mode
    server_resize_config.width = body.resize_w
    server_resize_config.height = body.resize_h
    return StreamConfigResponse(
        resize_mode=server_resize_config.mode,
        resize_w=server_resize_config.width,
        resize_h=server_resize_config.height,
    )


@router.get("/api/source/info", response_model=SourceInfo)
async def source_info(source: str = Query(...)):
    from src.video.source import VideoSource

    src = VideoSource(source)
    src.open()
    try:
        return SourceInfo(
            uri=source,
            is_live=src.is_live,
            fps=src.fps,
            frame_count=src.frame_count,
            duration_sec=src.duration_sec,
            width=src.size[0],
            height=src.size[1],
        )
    finally:
        src.release()


def _draw_detections(frame: np.ndarray, detections) -> None:
    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det.bbox]
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"{det.class_name} {det.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (x1, y1 - th - 4), (x1 + tw + 4, y1), (0, 255, 0), -1)
        cv2.putText(frame, label, (x1 + 2, y1 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)


@router.get("/api/stream")
async def video_stream(
    source: str = Query(...),
    seek: Optional[float] = Query(None, description="Seek to timestamp in seconds"),
    resize: str = Query("off", description="Resize mode: off|preset|ar|custom"),
    rw: int = Query(0, description="Resize target width"),
    rh: int = Query(0, description="Resize target height"),
):
    from src.video.source import VideoSource

    src = VideoSource(source)
    src.open()

    if seek is not None and not src.is_live:
        src.seek(seek)

    resize_cfg = ResizeConfig.from_params(resize, rw, rh)
    server_resize_config.mode = resize_cfg.mode
    server_resize_config.width = resize_cfg.width
    server_resize_config.height = resize_cfg.height

    loaded = ModelRegistry.get_first_loaded()
    model = loaded[1] if loaded else None

    engine = SyncEngine()
    await engine.start(src, model)

    queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=2)

    stats = stream_stats[source] = {
        "source": source,
        "fps": 0.0, "display_fps": 0, "latency_ms": 0.0, "frame_count": 0,
        "position_sec": 0.0, "inference_time_ms": 0.0, "detections": 0,
    }

    def on_frame(fr):
        frame = fr.frame
        if frame is None:
            return
        if fr.inference is not None and fr.inference.detections:
            _draw_detections(frame, fr.inference.detections)
            stats["detections"] = len(fr.inference.detections)
        else:
            stats["detections"] = 0
        ret, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if ret:
            try:
                queue.put_nowait(jpeg.tobytes())
            except asyncio.QueueFull:
                pass

        es = engine.stats()
        stats["fps"] = round(es.source_fps, 1)
        stats["display_fps"] = es.display_fps
        stats["latency_ms"] = round(es.latency_ms, 1)
        stats["frame_count"] = es.frames_processed
        stats["position_sec"] = round(es.position_sec, 1)
        stats["inference_time_ms"] = round(es.inference_time_ms, 1)

    engine.subscribe(on_frame)
    run_task = asyncio.create_task(engine.run())

    async def generate():
        try:
            while True:
                jpeg = await queue.get()
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                await asyncio.sleep(0)
        except asyncio.CancelledError:
            pass
        finally:
            await engine.stop()
            await run_task
            if source in stream_stats:
                del stream_stats[source]

    return StreamingResponse(
        generate(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-cache", "Pragma": "no-cache"},
    )
