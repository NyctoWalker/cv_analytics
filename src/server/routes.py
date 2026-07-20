import asyncio
from typing import Optional

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from src.models.registry import ModelRegistry
from src.pipeline.stream_manager import manager, stream_stats
from src.server.state import engine_config as server_engine_config
from src.server.state import resize_config as server_resize_config
from src.utils.resize import ResizeConfig

router = APIRouter()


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


class EngineConfigResponse(BaseModel):
    mode: str


class EngineConfigRequest(BaseModel):
    mode: str = "threaded"


@router.get("/api/engine/config", response_model=EngineConfigResponse)
async def get_engine_config():
    return EngineConfigResponse(mode=server_engine_config.mode)


@router.post("/api/engine/config", response_model=EngineConfigResponse)
async def set_engine_config(body: EngineConfigRequest):
    valid = {"threaded", "async", "mp"}
    if body.mode not in valid:
        raise HTTPException(400, f"Invalid engine mode: {body.mode}. Choose from {valid}")
    server_engine_config.mode = body.mode
    return EngineConfigResponse(mode=server_engine_config.mode)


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
    engine: str = Query("", description="Engine type: threaded|async|mp"),
):
    engine_type = engine if engine else server_engine_config.mode
    valid_engines = {"threaded", "async", "mp"}
    if engine_type not in valid_engines:
        engine_type = "threaded"

    resize_cfg = ResizeConfig.from_params(resize, rw, rh)
    server_resize_config.mode = resize_cfg.mode
    server_resize_config.width = resize_cfg.width
    server_resize_config.height = resize_cfg.height

    loaded = ModelRegistry.get_first_loaded()
    model = loaded[1] if loaded else None

    session = await manager.create(source, engine_type, model, seek)

    async def generate():
        try:
            while True:
                jpeg = await session.queue.get()
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                await asyncio.sleep(0)
        except asyncio.CancelledError:
            pass
        finally:
            loaded = ModelRegistry.get_first_loaded()
            if loaded is not None:
                await ModelRegistry.unload(loaded[0])
            await session.stop()
            manager.remove(session.session_id)

    return StreamingResponse(
        generate(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-cache", "Pragma": "no-cache"},
    )


class EngineSwitchRequest(BaseModel):
    source: str
    engine: str = "threaded"


@router.post("/api/engine/switch")
async def switch_engine(body: EngineSwitchRequest):
    valid = {"threaded", "async", "mp"}
    if body.engine not in valid:
        raise HTTPException(400, f"Invalid engine: {body.engine}. Choose from {valid}")
    # Unload model so user doesn't think it's still active on the new engine
    for mid in list(ModelRegistry.list_loaded()):
        await ModelRegistry.unload(mid)
    session = await manager.switch_by_source(body.source, body.engine, None)
    if session is None:
        raise HTTPException(404, f"No active stream for source: {body.source}")
    return {"status": "ok", "source": body.source, "engine": body.engine}
