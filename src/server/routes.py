import asyncio
import time
from collections import deque
from typing import Optional

import cv2
from fastapi import APIRouter, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from src.server.state import resize_config as server_resize_config
from src.utils.resize import ResizeConfig

router = APIRouter()

# live stats per source — updated by MJPEG generators, read by WS broadcaster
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


@router.get("/api/stream")
async def video_stream(
    source: str = Query(...),
    seek: Optional[float] = Query(None, description="Seek to timestamp in seconds"),
    resize: str = Query("off", description="Resize mode: off|preset|ar|custom"),
    rw: int = Query(0, description="Resize target width"),
    rh: int = Query(0, description="Resize target height"),
):
    from src.video.source import VideoSource

    resize_cfg = ResizeConfig.from_params(resize, rw, rh)

    src = VideoSource(source)
    src.open()

    if seek is not None and not src.is_live:
        src.seek(seek)

    seek_offset = seek if seek is not None and not src.is_live else 0.0
    frame_number = 0
    fps = src.fps

    stats = stream_stats[source] = {"fps": 0.0, "latency_ms": 0.0, "frame_count": 0, "position_sec": 0.0}

    async def generate():
        nonlocal frame_number
        failed_reads = 0
        frame_times: deque[float] = deque(maxlen=300)
        try:
            while True:
                t0 = time.perf_counter()
                frame = src.read()
                if frame is None:
                    if src.is_live:
                        failed_reads += 1
                        if failed_reads > 30:
                            break
                        await asyncio.sleep(0.1)
                        continue
                    break
                failed_reads = 0

                frame = resize_cfg.apply(frame)
                ret, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                if not ret:
                    continue

                elapsed = (time.perf_counter() - t0) * 1000
                frame_number += 1

                now = time.perf_counter()
                frame_times.append(now)
                cutoff = now - 1.0
                display_fps = sum(1 for t in frame_times if t > cutoff)

                pos_sec = 0.0 if src.is_live else (src.position_sec or seek_offset + frame_number / fps)

                stats["source"] = source
                stats["fps"] = round(fps, 1)
                stats["display_fps"] = display_fps
                stats["latency_ms"] = round(elapsed, 1)
                stats["frame_count"] = round(pos_sec * fps) if fps else frame_number
                stats["position_sec"] = round(pos_sec, 1)

                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg.tobytes() + b"\r\n"
                await asyncio.sleep(0)
        except asyncio.CancelledError:
            pass
        finally:
            src.release()

    return StreamingResponse(
        generate(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-cache", "Pragma": "no-cache"},
    )
