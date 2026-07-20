from enum import Enum
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


class SourceType(Enum):
    FILE = "file"
    RTSP = "rtsp"
    WEBCAM = "webcam"


class VideoSource:
    def __init__(self, uri: str) -> None:
        self._uri = uri
        self._cap: Optional[cv2.VideoCapture] = None
        self._source_type = self._detect_type(uri)

    def _detect_type(self, uri: str) -> SourceType:
        if not uri:
            msg = "URI is empty"
            raise ValueError(msg)
        if uri.startswith(("rtsp://", "rtmp://", "http://", "https://")):
            return SourceType.RTSP
        if uri.isdigit() or uri.startswith("dev"):
            return SourceType.WEBCAM
        if Path(uri).exists():
            return SourceType.FILE
        msg = f"Cannot determine source type for: {uri}"
        raise ValueError(msg)

    def open(self, backend: Optional[int] = None) -> None:
        if self._source_type == SourceType.WEBCAM:
            idx = int(self._uri) if self._uri.isdigit() else 0
            self._cap = cv2.VideoCapture(idx)
            import time
            time.sleep(0.3)
        elif self._source_type == SourceType.FILE:
            self._cap = cv2.VideoCapture(self._uri, backend or cv2.CAP_FFMPEG)
            if hasattr(cv2, 'CAP_PROP_N_THREADS') and backend is None:
                self._cap.set(cv2.CAP_PROP_N_THREADS, 1)
        else:
            self._cap = cv2.VideoCapture(self._uri)
            if hasattr(cv2, 'CAP_PROP_N_THREADS'):
                self._cap.set(cv2.CAP_PROP_N_THREADS, 1)
        if not self._cap or not self._cap.isOpened():
            msg = f"Failed to open video source: {self._uri}"
            raise RuntimeError(msg)

    def read(self) -> Optional[np.ndarray]:
        if self._cap is None:
            return None
        ret, frame = self._cap.read()
        return frame if ret else None

    @property
    def uri(self) -> str:
        return self._uri

    @property
    def source_type(self) -> SourceType:
        return self._source_type

    @property
    def is_live(self) -> bool:
        return self._source_type in (SourceType.RTSP, SourceType.WEBCAM)

    @property
    def fps(self) -> float:
        if self._cap is None:
            return 0.0
        return self._cap.get(cv2.CAP_PROP_FPS)

    @property
    def frame_count(self) -> int:
        if self._cap is None:
            return 0
        return int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))

    @property
    def duration_sec(self) -> float:
        if self.is_live or self._cap is None:
            return 0.0
        return self.frame_count / self.fps if self.fps > 0 else 0.0

    @property
    def size(self) -> tuple[int, int]:
        if self._cap is None:
            return (0, 0)
        w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return (w, h)

    @property
    def position_sec(self) -> float:
        if self._cap is None:
            return 0.0
        return self._cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0

    def seek(self, timestamp_sec: float) -> bool:
        if self.is_live or self._cap is None:
            return False
        msec = int(timestamp_sec * 1000)
        return self._cap.set(cv2.CAP_PROP_POS_MSEC, msec)

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
