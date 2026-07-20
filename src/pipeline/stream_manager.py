import asyncio
import sys
import time
import uuid
from typing import Optional

import cv2

from src.models.registry import ModelRegistry
from src.pipeline.base import FrameResult
from src.pipeline.factory import create_engine
from src.video.source import VideoSource

stream_stats: dict[str, dict] = {}


class StreamSession:
    def __init__(self, source_uri: str, session_id: str) -> None:
        self.session_id = session_id
        self.source_uri = source_uri
        self.source = VideoSource(source_uri)
        self.source.open()
        self.queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=2)
        self.engine_type: str = ""
        self.engine = None
        self.run_task: Optional[asyncio.Task] = None
        self.stats_entry: dict = {
            "session_id": session_id,
            "source": source_uri,
            "fps": 0.0, "display_fps": 0, "latency_ms": 0.0, "frame_count": 0,
            "position_sec": 0.0, "inference_time_ms": 0.0, "detections": 0,
            "task_type": "", "engine_type": "",
        }
        stream_stats[session_id] = self.stats_entry

    async def start(self, engine_type: str, model, seek_pos: Optional[float] = None) -> None:
        if seek_pos is not None and not self.source.is_live:
            self.source.seek(seek_pos)
        self.engine_type = engine_type
        self.stats_entry["engine_type"] = engine_type
        self.engine = create_engine(engine_type)
        await self.engine.start(self.source, model)
        self.engine.subscribe(self._on_frame)
        self.run_task = asyncio.create_task(self.engine.run())

    def _on_frame(self, fr: FrameResult) -> None:
        frame = fr.frame
        if frame is None and fr.encoded_jpeg is None:
            return
        detections = len(fr.inference.detections) if fr.inference is not None and fr.inference.detections else 0
        # For MP engine, inference is None but detections are in engine stats
        if detections == 0 and self.engine is not None:
            es = self.engine.stats()
            detections = es.detections
        self.stats_entry["detections"] = detections
        if fr.encoded_jpeg is not None:
            jpeg_bytes = fr.encoded_jpeg
            encode_ms = 0.0
        elif frame is not None:
            t0 = time.perf_counter()
            ret, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            encode_ms = (time.perf_counter() - t0) * 1000
            if ret:
                jpeg_bytes = jpeg.tobytes()
            else:
                return
        else:
            return

        try:
            self.queue.put_nowait(jpeg_bytes)
        except asyncio.QueueFull:
            pass

        if self.engine is not None:
            es = self.engine.stats()
            self.stats_entry["fps"] = round(es.source_fps, 1)
            self.stats_entry["display_fps"] = es.display_fps
            self.stats_entry["latency_ms"] = round(es.latency_ms + encode_ms, 1)
            self.stats_entry["frame_count"] = es.frames_processed
            self.stats_entry["position_sec"] = round(es.position_sec, 1)
            self.stats_entry["inference_time_ms"] = round(es.inference_time_ms, 1)
            self.stats_entry["task_type"] = es.task_type

    async def switch_engine(self, new_engine_type: str, model) -> None:
        last_pos = self.stats_entry.get("position_sec", 0.0)
        await self._stop_engine()
        try:
            self.source.release()
            self.source = VideoSource(self.source_uri)
            backend = cv2.CAP_MSMF if sys.platform == "win32" else None
            self.source.open(backend=backend)
            if last_pos > 0 and not self.source.is_live:
                self.source.seek(last_pos)
            self.engine_type = new_engine_type
            self.stats_entry["engine_type"] = new_engine_type
            self.engine = create_engine(new_engine_type)
            await self.engine.start(self.source, model)
            self.engine.subscribe(self._on_frame)
            self.run_task = asyncio.create_task(self.engine.run())
        except Exception:
            self.engine = None
            self.run_task = None
            raise

    async def _stop_engine(self) -> None:
        if self.run_task is not None:
            self.run_task.cancel()
            try:
                await self.run_task
            except asyncio.CancelledError:
                pass
            self.run_task = None
        if self.engine is not None:
            try:
                await self.engine.stop()
            except Exception:
                pass
            self.engine = None

    async def stop(self) -> None:
        await self._stop_engine()
        if self.source is not None:
            self.source.release()
            self.source = None
        if self.session_id in stream_stats:
            del stream_stats[self.session_id]

    async def pause(self) -> None:
        if self.engine is not None:
            await self.engine.pause()

    async def resume(self) -> None:
        if self.engine is not None:
            await self.engine.resume()

    async def seek(self, timestamp_sec: float) -> None:
        if self.engine is not None:
            await self.engine.seek(timestamp_sec)


class StreamManager:
    def __init__(self) -> None:
        self._sessions: dict[str, StreamSession] = {}

    async def create(self, source_uri: str, engine_type: str, model, seek_pos: Optional[float] = None) -> StreamSession:
        # Clean up any existing sessions for this source
        existing = self.find_by_source(source_uri)
        for s in existing:
            await s.stop()
        
        session_id = str(uuid.uuid4())
        session = StreamSession(source_uri, session_id)
        await session.start(engine_type, model, seek_pos)
        self._sessions[session_id] = session
        return session

    def find_by_source(self, source_uri: str) -> list[StreamSession]:
        return [s for s in self._sessions.values() if s.source_uri == source_uri]

    def get(self, session_id: str):
        return self._sessions.get(session_id)

    async def switch_by_source(self, source_uri: str, new_engine_type: str, model):
        sessions = self.find_by_source(source_uri)
        if not sessions:
            return None
        for s in sessions:
            await s.switch_engine(new_engine_type, model)
        return sessions[0]

    def remove(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)

    async def stop_all(self) -> None:
        sessions = list(self._sessions.values())
        for s in sessions:
            await s.stop()


manager = StreamManager()
